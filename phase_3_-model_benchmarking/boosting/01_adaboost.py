"""AdaBoost (AdaBoost.R2 with decision trees): forecast PM2.5 24 hours ahead.

Same 6 stages as 03_xgboost.py: load, tune, train, validate, test, report.

How AdaBoost differs from gradient boosting:
  gradient boosting  -> each new tree predicts the ERRORS left by the trees so far
  AdaBoost           -> each new tree is trained on a re-weighted copy of the data where badly
                        predicted rows count more; the final answer is a weighted median of trees
AdaBoost has no early stopping and is single-threaded CPU code in scikit-learn, so it is by far
the slowest here, and tuning uses fewer rows. The number of trees is chosen the same way as for the
other models: grow MAX_TREES, read the val MSE every CURVE_STEP trees, keep the fewest trees within
TREE_TOLERANCE of the lowest val MSE.

Run:   python 01_adaboost.py   [--trials 10]
"""
import argparse
import json
import os
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import AdaBoostRegressor
from sklearn.tree import DecisionTreeRegressor

# =================================================================== settings shared by all boosting scripts
# Keep these IDENTICAL in all five boosting files so the benchmark stays fair
# (only exception: TUNE_TRAIN_ROWS is smaller here because AdaBoost is slow).
HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent.parent
FEATURES_FILE = Path(os.environ.get(
    "FEATURES_FILE", PROJECT / "phase 2 - preprocessing" / "data" / "features.parquet"))
RESULTS = HERE / "results"

NON_FEATURES = ["StationId", "City", "Datetime", "y", "split"]   # never given to a model
WARN_THRESHOLD = 90.0        # "Poor or worse" PM2.5 in µg/m³ (CPCB band)
SEED = 42

TUNE_TRAIN_ROWS = 100_000    # train rows per tuning trial (smaller: AdaBoost is slow)
TUNE_VAL_ROWS = 150_000      # val rows used to score each tuning trial
REFIT_ON_TRAIN_VAL = True    # after tuning, retrain on train + val before scoring test
USE_LOG_TARGET = False       # True = learn log(1 + PM2.5); try it as an experiment

# Model selection (tuning, tree count) uses validation MSE: it is the loss every model here
# minimises during training (squared error), and it punishes the big misses on polluted days
# that matter most for warnings. MAE, RMSE etc. are still reported for every split.
TREE_TOLERANCE = 0.005       # tree count = FEWEST trees whose val MSE is within 0.5% of the lowest
                             # (~0.25% in RMSE); past that point extra trees buy ~nothing but cost
                             # training time, prediction time and model size

torch.manual_seed(SEED)


# ------------------------------------------------------------------ device
def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


DEVICE = pick_device()
HAS_CUDA = DEVICE.type == "cuda"                       # XGBoost / CatBoost can use it
METRIC_DTYPE = torch.float32 if DEVICE.type == "mps" else torch.float64   # MPS has no float64
print(f"torch {torch.__version__} | device for metrics: {DEVICE} | CUDA for boosting: {HAS_CUDA}")


# ------------------------------------------------------------------ data
def load_data():
    """Read the feature table and split it into train / val / test (gap rows are dropped)."""
    df = pd.read_parquet(FEATURES_FILE)
    df = df[df["split"] != "gap"]
    features = [c for c in df.columns if c not in NON_FEATURES]
    parts = {s: df[df["split"] == s].reset_index(drop=True) for s in ("train", "val", "test")}
    del df
    for s, d in parts.items():
        print(f"{s:5s}: {len(d):>9,} rows   {d.Datetime.min():%Y-%m-%d} -> {d.Datetime.max():%Y-%m-%d}")
    print(f"features: {len(features)}")
    return parts, features


def xy(d, features):
    """Feature matrix X and target y as float32 CPU tensors (float32 = half the memory of float64)."""
    # np.array(..., copy=True): parquet can hand back read-only memory, which torch warns about
    X = torch.from_numpy(np.array(d[features].to_numpy(dtype=np.float32), copy=True))
    y = torch.from_numpy(np.array(d["y"].to_numpy(dtype=np.float32), copy=True))
    return X, y


def join(*tensors):
    """Stack tensors on top of each other (used to build train + val for the final refit)."""
    return torch.cat(tensors, dim=0)


def to_lib(t):
    """Hand a tensor to a boosting library (they want numpy; CPU tensors convert without copying)."""
    return t.detach().cpu().numpy()


def from_lib(a):
    """Turn a library's numpy output back into a float32 tensor."""
    return torch.as_tensor(np.asarray(a), dtype=torch.float32)


def stratified_sample(d, n_rows, seed=SEED):
    """Random rows taken evenly from every station x month, so no station or season is lost."""
    if n_rows is None or len(d) <= n_rows:
        return d
    frac = n_rows / len(d)
    keys = [d["StationId"], d["Datetime"].dt.month]
    return d.groupby(keys, group_keys=False).sample(frac=frac, random_state=seed).reset_index(drop=True)


def encode_target(y):
    """What the model learns. Plain PM2.5 by default, log(1 + PM2.5) if USE_LOG_TARGET."""
    return torch.log1p(y) if USE_LOG_TARGET else y


def decode_prediction(p):
    """Turn a model output back into PM2.5 (µg/m³). Negative values are impossible, so clamp at 0."""
    p = from_lib(p) if not torch.is_tensor(p) else p
    p = torch.expm1(p) if USE_LOG_TARGET else p
    return p.clamp_min(0)


# ------------------------------------------------------------------ metrics (all torch)
def _t(x):
    """Any array-like -> tensor on DEVICE in the metric precision."""
    t = x if torch.is_tensor(x) else torch.from_numpy(np.array(x, copy=True))   # copy: may be read-only
    return t.to(DEVICE, METRIC_DTYPE)


def mae(y, p):
    return float((_t(p) - _t(y)).abs().mean())


def mse(y, p):
    return float(((_t(p) - _t(y)) ** 2).mean())


def average_precision(labels, scores):
    """PR-AUC (average precision), same definition as sklearn's average_precision_score.

    Sort by score from high to low. At every distinct score we could put the warning threshold;
    there we read precision and recall. AP = sum over thresholds of (recall gained) x precision.
    """
    order = torch.argsort(scores, descending=True)
    s, l = scores[order], labels[order].to(METRIC_DTYPE)
    tp = torch.cumsum(l, 0)
    fp = torch.cumsum(1 - l, 0)
    # keep only the last row of each group of equal scores (ties share one threshold)
    _, counts = torch.unique_consecutive(s, return_counts=True)
    ends = torch.cumsum(counts, 0) - 1
    tp, fp = tp[ends], fp[ends]
    precision = tp / (tp + fp)
    recall = tp / tp[-1]
    recall_prev = torch.cat([torch.zeros(1, device=recall.device, dtype=recall.dtype), recall[:-1]])
    return float(torch.sum((recall - recall_prev) * precision))


def regression_metrics(y, pred, persistence):
    """All the numbers the brief asks for, for one set of predictions."""
    y, p, pers = _t(y), _t(pred), _t(persistence)
    err = p - y

    mae_ = err.abs().mean()
    rmse = torch.sqrt((err ** 2).mean())
    r2 = 1 - (err ** 2).sum() / ((y - y.mean()) ** 2).sum()
    top = y >= torch.quantile(y.cpu(), 0.9).to(y.device)   # the 10% most polluted hours
    mae_top = err[top].abs().mean()
    mae_pers = (pers - y).abs().mean()

    true_warn = y > WARN_THRESHOLD                         # was it really Poor or worse?
    pred_warn = p > WARN_THRESHOLD                         # did we warn?
    tp = (true_warn & pred_warn).sum()
    precision = tp / pred_warn.sum().clamp_min(1)
    recall = tp / true_warn.sum().clamp_min(1)
    f1 = 2 * precision * recall / (precision + recall).clamp_min(1e-12)
    pr_auc = average_precision(true_warn, p) if bool(true_warn.any()) else float("nan")

    out = {"MAE": mae_, "RMSE": rmse, "R2": r2, "MAE_top10pct": mae_top,
           "persistence_MAE": mae_pers, "skill_vs_persistence": 1 - mae_ / mae_pers,
           "warn_precision": precision, "warn_recall": recall, "warn_F1": f1}
    out = {k: float(v) for k, v in out.items()}
    out["PR_AUC"] = pr_auc
    return out


def evaluate(name, split, d, pred, extra=None):
    """One row of the results table: model, split, metrics, plus anything extra (timings, size)."""
    row = {"model": name, "split": split, "rows": len(d)}
    row.update(regression_metrics(d["y"].values, pred, d["pm25_lag0"].values))
    row.update(extra or {})
    return row


# ------------------------------------------------------------------ timing
class Timer:
    """with Timer() as t: ...   then t.seconds holds how long the block took."""
    def __enter__(self):
        if HAS_CUDA:
            torch.cuda.synchronize()
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        if HAS_CUDA:
            torch.cuda.synchronize()
        self.seconds = time.perf_counter() - self._t0


# ------------------------------------------------------------------ tuning
def sample_params(space, gen):
    """Draw one random setting from a search space, using a torch random generator.

    A space entry can be:
      [a, b, c]              pick one of these values
      ("int", lo, hi)        whole number between lo and hi
      ("float", lo, hi)      decimal between lo and hi
      ("log", lo, hi)        decimal, spread evenly on a log scale (good for learning rates)
      ("logint", lo, hi)     whole number on a log scale (good for leaf sizes)
    """
    def u():                                   # one uniform number in [0, 1)
        return float(torch.rand(1, generator=gen))

    out = {}
    for k, v in space.items():
        if isinstance(v, list):
            out[k] = v[int(torch.randint(len(v), (1,), generator=gen))]
        elif v[0] == "int":
            out[k] = int(torch.randint(v[1], v[2] + 1, (1,), generator=gen))
        elif v[0] == "float":
            out[k] = v[1] + (v[2] - v[1]) * u()
        elif v[0] == "log":
            out[k] = float(np.exp(np.log(v[1]) + (np.log(v[2]) - np.log(v[1])) * u()))
        elif v[0] == "logint":
            out[k] = int(round(np.exp(np.log(v[1]) + (np.log(v[2]) - np.log(v[1])) * u())))
        else:
            raise ValueError(f"unknown search-space entry {k}: {v}")
    return out


def random_search(name, space, n_trials, run_trial, seed=SEED):
    """Tuning stage A: try n_trials random settings (all settings change at once).

    run_trial(params) fits on the tuning sample of train (2015-18) and must return
    (val_MSE, extra_info_dict), scored on the tuning sample of val (2019). Test is never used.
    Returns the best params, its val MSE, its extra info and a log of every trial.
    """
    gen = torch.Generator().manual_seed(seed)
    log, best = [], None
    print(f"\n[{name}] tuning stage A: {n_trials} random trials (scored by val MSE)")
    for i in range(n_trials):
        params = sample_params(space, gen)
        with Timer() as t:
            score, extra = run_trial(params)
        log.append({"trial": i, **params, **extra, "val_MSE": score, "seconds": round(t.seconds, 1)})
        flag = ""
        if best is None or score < best[0]:
            best, flag = (score, params, extra), "  <- best so far"
        print(f"  trial {i:2d}  val MSE {score:9.1f} (RMSE {score ** 0.5:6.2f})  ({t.seconds:5.1f}s){flag}")
    print(f"[{name}] best params: {best[1]}  {best[2]}")
    return best[1], best[0], best[2], log


def _same(a, b):
    """Equal setting values (None-safe, so None and -1 or 0 are never mixed up)."""
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, str) or isinstance(b, str):
        return a == b
    return float(a) == float(b)


def _label(v):
    if v is None:
        return "None"
    if isinstance(v, float) and not v.is_integer():
        return f"{v:.4g}"
    return str(int(v)) if isinstance(v, (int, float)) and not isinstance(v, bool) else str(v)


def validation_curves(name, grid, params, score, info, run_trial):
    """Tuning stage B: one validation curve per setting, starting from the stage-A winner.

    For each setting in `grid` (in order) every listed value is tried while all other settings are
    held fixed, recording train MSE and val MSE (same tuning samples as stage A). If a value beats
    the current best val MSE, the setting moves there before the next curve (one pass of coordinate
    descent). The current value is always part of its curve, so the final choice is the lowest val
    MSE seen in stage A or B. Returns the refined params, its val MSE and one row per point.
    """
    params, rows = dict(params), []
    print(f"\n[{name}] tuning stage B: validation curves "
          f"({sum(len(v) for v in grid.values())} fits, one setting at a time, scored by val MSE)")
    for p, values in grid.items():
        current = params[p]
        curve = [{"value": current, "val_MSE": score, **info, "seconds": 0.0, "start": True}]
        for v in values:
            if _same(v, current):
                continue
            with Timer() as t:
                s, extra = run_trial({**params, p: v})
            curve.append({"value": v, "val_MSE": s, **extra, "seconds": round(t.seconds, 1), "start": False})
        best = min(curve, key=lambda r: r["val_MSE"])
        if best["val_MSE"] < score:
            params[p], score, info = best["value"], best["val_MSE"], {k: best[k] for k in info}
        for r in curve:
            v = r["value"]
            rows.append({"setting": p, "value": _label(v),
                         "value_num": float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else np.nan,
                         "chosen": _same(v, params[p]),
                         **{k: r[k] for k in r if k != "value"}})
        pts = "  ".join(f"{_label(r['value'])}:{r['val_MSE']:.0f}" for r in curve)
        print(f"  {p:18s} -> {_label(params[p]):>8s}   val MSE by value  {pts}")
    print(f"[{name}] final params: {params}  val MSE {score:.1f} (RMSE {score ** 0.5:.2f})")
    return params, score, rows


def pick_n_trees(trees, val_mse, tol=TREE_TOLERANCE):
    """Fewest trees whose val MSE is within `tol` (relative) of the lowest val MSE on the curve.

    Validation curves fall fast, then go almost flat: the exact minimum often sits hundreds of trees
    after the point where the error stopped improving in any meaningful way. Those extra trees cost
    time and memory for a gain far smaller than the noise between years, so we stop at the start of
    the plateau instead of at the exact minimum.
    """
    trees, val_mse = np.asarray(trees), np.asarray(val_mse, dtype=float)
    return int(trees[np.argmax(val_mse <= val_mse.min() * (1 + tol))])


# ------------------------------------------------------------------ saving
def save_model(model, name):
    """Save the final model (retrained on 2015-19) as results/<name>/model_final.joblib.

    Returns its size in MB (needed for the efficiency analysis). Use this model on 2020 (test)
    and in the UI. To recreate the 2015-18 model for an experiment on 2019, retrain with the
    settings in best_params.json and the tree count in metadata.json (same seed = same model).
    """
    out = RESULTS / name
    out.mkdir(parents=True, exist_ok=True)
    path = out / "model_final.joblib"
    joblib.dump(model, path, compress=3)
    return path.stat().st_size / 1e6


def _versions():
    from importlib.metadata import version, PackageNotFoundError
    out = {}
    for pkg in ["torch", "numpy", "pandas", "scikit-learn", "xgboost", "lightgbm", "catboost"]:
        try:
            out[pkg] = version(pkg)
        except PackageNotFoundError:
            pass
    return out


def save_metadata(name, features, best_params, n_trees, **extra):
    """Everything needed to reuse a saved model later (experiments, UI) without re-reading the script."""
    meta = {
        "model": name,
        "target": "PM2.5 (µg/m³) at t+24 h",
        "features": features,                 # exact columns, in the exact order the model expects
        "use_log_target": USE_LOG_TARGET,     # if True, the raw model output must go through expm1
        "warn_threshold": WARN_THRESHOLD,
        "best_params": best_params,
        "n_trees": n_trees,
        "selection": {"metric": "val MSE", "tree_tolerance": TREE_TOLERANCE,
                      "tree_rule": "fewest trees within tree_tolerance of the lowest val MSE"},
        "refit_on_train_val": REFIT_ON_TRAIN_VAL,
        "model_file": "model_final.joblib (trained 2015-19; use on test and in the UI)",
        "seed": SEED,
        "library_versions": _versions(),      # joblib files only load reliably with the same versions
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        **extra,
    }
    (RESULTS / name / "metadata.json").write_text(json.dumps(meta, indent=2, default=str))


def save_learning_curve(name, trees, val_mse, val_mae, n_trees):
    """Val error vs number of trees of the 2015-18 model -> results/<name>/learning_curve.csv.

    `chosen` = the tree count we use (start of the plateau), `lowest` = the exact minimum.
    Errors are in the units the model learns in: µg/m³, or log units if USE_LOG_TARGET is True.
    """
    out = RESULTS / name
    out.mkdir(parents=True, exist_ok=True)
    trees, val_mse = np.asarray(trees), np.asarray(val_mse, dtype=float)
    pd.DataFrame({"trees": trees, "val_MSE": val_mse, "val_MAE": np.asarray(val_mae, dtype=float),
                  "chosen": trees == n_trees, "lowest": trees == trees[np.argmin(val_mse)],
                  "tolerance": TREE_TOLERANCE, "log_units": USE_LOG_TARGET}).to_csv(
        out / "learning_curve.csv", index=False)


def load_model(name):
    """Load a saved final model and its metadata.   model, meta = load_model("XGBoost")"""
    out = RESULTS / name
    model = joblib.load(out / "model_final.joblib")
    meta = json.loads((out / "metadata.json").read_text())
    return model, meta


def predict_saved(model, meta, df):
    """PM2.5 forecasts from a saved model for any DataFrame that has the phase 2 feature columns."""
    X = df[meta["features"]].to_numpy(dtype=np.float32)
    p = from_lib(model.predict(X))
    if meta["use_log_target"]:
        p = torch.expm1(p)
    return p.clamp_min(0)


def prediction_frame(d, pred):
    """Predictions next to the truth and persistence, kept for error analysis and the UI."""
    return pd.DataFrame({"StationId": d["StationId"].values, "City": d["City"].values,
                         "Datetime": d["Datetime"].values, "y": d["y"].values,
                         "pred": to_lib(pred).astype(np.float32),
                         "persistence": d["pm25_lag0"].values})


def save_outputs(name, best_params, tuning_log, metric_rows, predictions,
                 features=None, importances=None, curves=None):
    """Write everything for one model to results/<name>/ and update results/benchmark.csv."""
    out = RESULTS / name
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(tuning_log).sort_values("val_MSE").to_csv(out / "tuning_trials.csv", index=False)
    vc = out / "validation_curves.csv"
    if curves:
        pd.DataFrame(curves).to_csv(vc, index=False)
    elif vc.exists():
        vc.unlink()                                      # stale curves from an older run
    (out / "best_params.json").write_text(json.dumps(best_params, indent=2))
    m = pd.DataFrame(metric_rows)
    m.to_csv(out / "metrics.csv", index=False)
    for split, frame in predictions.items():
        frame.to_parquet(out / f"predictions_{split}.parquet", index=False)
    if importances is not None:
        (pd.DataFrame({"feature": features, "importance": np.asarray(importances)})
         .sort_values("importance", ascending=False)
         .to_csv(out / "feature_importance.csv", index=False))

    bench = RESULTS / "benchmark.csv"
    old = pd.read_csv(bench) if bench.exists() else pd.DataFrame()
    if len(old):
        old = old[old["model"] != name]                  # replace this model's old rows
    pd.concat([old, m], ignore_index=True).to_csv(bench, index=False)

    show = ["split", "MAE", "RMSE", "R2", "MAE_top10pct", "skill_vs_persistence", "warn_F1", "PR_AUC"]
    print(f"\n[{name}] results (saved to {out})")
    print(m[show].round(3).to_string(index=False))


# =================================================================== model-specific part
NAME = "AdaBoost"
FINAL_TRAIN_ROWS = 300_000   # AdaBoost is single-threaded: on all 842k rows, 300 trees take hours.
                             # 300k rows spread evenly over stations x months keeps every station
                             # and season. Set None to use everything. SAY WHICH in the report.
MAX_TREES = 200              # upper limit on trees; the validation curve chooses the real number
CURVE_STEP = 5               # val error is read after every 5 trees

SEARCH_SPACE = {             # stage A: random search
    "learning_rate":    ("log", 0.01, 1.0),        # shrinks each tree's say in the final vote
    "loss":             ["linear", "square", "exponential"],   # how errors turn into row weights
    "max_depth":        ("int", 4, 8),             # depth of each tree
    "min_samples_leaf": ("logint", 20, 500),
}

SWEEP_GRID = {               # stage B: validation curves (kept small: every fit takes minutes)
    "learning_rate":    [0.01, 0.05, 0.2, 1.0],
    "loss":             ["linear", "square", "exponential"],
    "max_depth":        [4, 6, 8, 10],
    "min_samples_leaf": [20, 100, 500],
}


def make_model(params, n_trees=MAX_TREES):
    p = dict(params)
    tree = DecisionTreeRegressor(max_depth=p.pop("max_depth"),
                                 min_samples_leaf=p.pop("min_samples_leaf"), random_state=SEED)
    return AdaBoostRegressor(estimator=tree, n_estimators=n_trees, random_state=SEED, **p)


def fit(model, X, y):
    return model.fit(to_lib(X), to_lib(encode_target(y)))


def median_of_first(model, X, counts, chunk=100_000):
    """AdaBoost's prediction using only the first k trees, for every k in `counts` -> {k: tensor}.

    Same formula as AdaBoostRegressor.predict (weighted median of the trees' outputs, weights =
    estimator_weights_), but every tree predicts each row only once, so a whole learning curve
    costs about one predict() instead of one per point.
    """
    Xn = to_lib(X)
    trees = model.estimators_
    w = torch.as_tensor(model.estimator_weights_[:len(trees)], dtype=torch.float64)
    out = {k: torch.empty(len(Xn), dtype=torch.float32) for k in counts}
    for s in range(0, len(Xn), chunk):
        P = torch.as_tensor(np.stack([t.predict(Xn[s:s + chunk]) for t in trees], axis=1))  # rows x trees
        for k in counts:
            pk = P[:, :k]
            order = torch.argsort(pk, dim=1)
            cdf = torch.cumsum(w[:k][order], dim=1)
            pos = torch.searchsorted(cdf, 0.5 * cdf[:, -1:]).clamp_max(k - 1)   # first cdf >= half
            out[k][s:s + chunk] = pk.gather(1, order.gather(1, pos))[:, 0].float()
    return out


def predict(model, X, n_trees=None):
    """Forecast with the first n_trees trees (default: all of them)."""
    if n_trees is None or n_trees >= len(model.estimators_):
        return decode_prediction(model.predict(to_lib(X)))
    return decode_prediction(median_of_first(model, X, [n_trees])[n_trees])


def tree_curve(model, X_val, y_val):
    """(tree counts, val MSE, val MAE) every CURVE_STEP trees, scored on PM2.5 in µg/m³."""
    n = len(model.estimators_)       # can be < MAX_TREES: AdaBoost stops if a tree is no better than chance
    counts = sorted(set(range(CURVE_STEP, n + 1, CURVE_STEP)) | {1, n})
    preds = median_of_first(model, X_val, counts)
    mses = [mse(y_val, decode_prediction(preds[k])) for k in counts]
    maes = [mae(y_val, decode_prediction(preds[k])) for k in counts]
    return np.array(counts), mses, maes


def main(n_trials, run_curves=True):
    # 1. LOAD
    parts, feats = load_data()
    train, val, test = parts["train"], parts["val"], parts["test"]
    train_fit = stratified_sample(train, FINAL_TRAIN_ROWS)
    X_tr, y_tr = xy(train_fit, feats)
    X_va, y_va = xy(val, feats)
    X_te, _ = xy(test, feats)

    # 2. TUNE (train sample -> val sample; every setting is scored with the tree count it would get)
    X_ts, y_ts = xy(stratified_sample(train, TUNE_TRAIN_ROWS), feats)
    X_vs, y_vs = xy(stratified_sample(val, TUNE_VAL_ROWS), feats)

    def trial(params):
        m = fit(make_model(params), X_ts, y_ts)
        trees, val_mse, val_mae = tree_curve(m, X_vs, y_vs)
        n = pick_n_trees(trees, val_mse)
        i = int(np.flatnonzero(trees == n)[0])
        return val_mse[i], {"trees": n, "val_MAE": val_mae[i], "train_MSE": mse(y_ts, predict(m, X_ts, n))}

    best_params, score, info, log = random_search(NAME, SEARCH_SPACE, n_trials, trial)
    curves = []
    if run_curves:
        best_params, score, curves = validation_curves(NAME, SWEEP_GRID, best_params, score, info, trial)

    # 3. TRAIN on all of train (or FINAL_TRAIN_ROWS of it): the val MSE curve picks the tree count,
    #    then fit exactly that many
    long_model = fit(make_model(best_params), X_tr, y_tr)
    trees, val_mse, val_mae = tree_curve(long_model, X_va, y_va)
    n_trees = pick_n_trees(trees, val_mse)
    save_learning_curve(NAME, trees, val_mse, val_mae, n_trees)
    print(f"\n[{NAME}] val MSE is lowest at {trees[np.argmin(val_mse)]} trees; "
          f"within {TREE_TOLERANCE:.1%} of that from {n_trees} trees -> using {n_trees}")
    del long_model
    with Timer() as t_train:
        model = fit(make_model(best_params, n_trees), X_tr, y_tr)
    n_trees = len(model.estimators_)
    print(f"[{NAME}] trained on {len(y_tr):,} rows in {t_train.seconds:.0f}s, {n_trees} trees")

    # 4. VALIDATE
    p_tr = predict(model, X_tr)
    with Timer() as t_pred:
        p_va = predict(model, X_va)

    # 5. TEST
    final, refit_s = model, 0.0
    if REFIT_ON_TRAIN_VAL:
        # use the same share of val rows as of train rows, so the refit stays affordable
        share = len(train_fit) / len(train)
        X_vf, y_vf = xy(stratified_sample(val, None if share >= 1 else int(share * len(val))), feats)
        X_all, y_all = join(X_tr, X_vf), join(y_tr, y_vf)
        with Timer() as t_refit:
            final = fit(make_model(best_params, n_trees), X_all, y_all)
        refit_s = t_refit.seconds
        del X_all, y_all
    p_te = predict(final, X_te)

    # 6. REPORT
    size_mb = save_model(final, NAME)                 # final model only (2015-19)
    save_metadata(NAME, feats, best_params, n_trees, train_rows_used=len(y_tr))
    eff = {"n_trees": n_trees, "device": "cpu", "train_rows_used": len(y_tr),
           "train_seconds": t_train.seconds, "refit_seconds": refit_s,
           "predict_ms_per_1k_rows": t_pred.seconds / len(y_va) * 1e6, "model_size_MB": size_mb}
    rows = [evaluate(NAME, "train", train_fit, p_tr, eff),
            evaluate(NAME, "val", val, p_va, eff),
            evaluate(NAME, "test", test, p_te, eff)]
    save_outputs(NAME, best_params, log, rows,
                 {"val": prediction_frame(val, p_va), "test": prediction_frame(test, p_te)},
                 feats, final.feature_importances_, curves)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=10, help="random-search trials (tuning stage A)")
    ap.add_argument("--no-curves", action="store_true", help="skip the validation curves (tuning stage B)")
    a = ap.parse_args()
    main(a.trials, run_curves=not a.no_curves)
