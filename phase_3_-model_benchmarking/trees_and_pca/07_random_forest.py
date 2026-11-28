"""Random Forest (scikit-learn RandomForestRegressor): forecast PM2.5 24 hours ahead.

Same 6 stages as the boosting scripts: load, tune, train, validate, test, report.
The shared settings and helpers below are copied unchanged from ../boosting/.

A random forest grows many deep trees, each on a random bootstrap sample of the rows and with a
random subset of features at each split, and averages them. Averaging cancels much of the
overfitting a single tree shows. Unlike boosting, extra trees never make it worse, they only
stop helping, so the tree count is chosen as the smallest count within 0.5% of the best val MSE
(trees are added in steps with warm_start, so nothing is trained twice).

Model selection uses validation MSE, the same as the boosting and decision tree scripts: it is the
loss the trees minimise (squared error), and it weights the large misses on polluted days.

Memory / time: each tree sees a share of the rows (max_samples, tuned between 20% and 50%), and
leaves hold at least 20 hours. All 842k train rows are still used across the forest. If your
machine runs out of memory, set FINAL_TRAIN_ROWS (e.g. 400_000) and say so in the report.

Run:   python 07_random_forest.py   [--trials 10]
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
from sklearn.ensemble import RandomForestRegressor

# =================================================================== settings shared by all phase 3 model scripts
# Copied from ../boosting/ (only PROJECT differs: this file sits one folder deeper than the repo root).
HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent.parent    # repo root
FEATURES_FILE = Path(os.environ.get(
    "FEATURES_FILE", PROJECT / "phase 2 - preprocessing" / "data" / "features.parquet"))
RESULTS = HERE / "results"

NON_FEATURES = ["StationId", "City", "Datetime", "y", "split"]   # never given to a model
WARN_THRESHOLD = 90.0        # "Poor or worse" PM2.5 in µg/m³ (CPCB band)
SEED = 42

TUNE_TRAIN_ROWS = 200_000    # train rows used in each tuning trial (keeps tuning fast)
TUNE_VAL_ROWS = 150_000      # val rows used to score each tuning trial
REFIT_ON_TRAIN_VAL = True    # after tuning, retrain on train + val before scoring test
USE_LOG_TARGET = False       # True = learn log(1 + PM2.5); try it as an experiment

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
    """Try n_trials random settings. run_trial(params) must return (val_MSE, extra_info_dict).

    Returns the best params, its extra info, and a log of every trial.
    """
    gen = torch.Generator().manual_seed(seed)
    log, best = [], None
    print(f"\n[{name}] tuning: {n_trials} random trials")
    for i in range(n_trials):
        params = sample_params(space, gen)
        with Timer() as t:
            score, extra = run_trial(params)
        log.append({"trial": i, **params, **extra, "val_MSE": score, "seconds": round(t.seconds, 1)})
        flag = ""
        if best is None or score < best[0]:
            best, flag = (score, params, extra), "  <- best so far"
        print(f"  trial {i:2d}  val MSE {score:9.2f}  val MAE {extra['val_MAE']:7.3f}  ({t.seconds:5.1f}s){flag}")
    print(f"[{name}] best params: {best[1]}  {best[2]}")
    return best[1], best[2], log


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
        "refit_on_train_val": REFIT_ON_TRAIN_VAL,
        "model_file": "model_final.joblib (trained 2015-19; use on test and in the UI)",
        "seed": SEED,
        "library_versions": _versions(),      # joblib files only load reliably with the same versions
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        **extra,
    }
    (RESULTS / name / "metadata.json").write_text(json.dumps(meta, indent=2, default=str))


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
                 features=None, importances=None):
    """Write everything for one model to results/<name>/ and update results/benchmark.csv."""
    out = RESULTS / name
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(tuning_log).sort_values("val_MSE").to_csv(out / "tuning_trials.csv", index=False)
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
NAME = "RandomForest"
FINAL_TRAIN_ROWS = None      # None = all train rows. Set e.g. 400_000 only if memory runs out.
TUNE_TREES = 60              # trees per tuning trial (enough to rank settings)
TREE_STEPS = [25, 50, 100, 150, 200]   # tree counts checked on val for the final model
N_JOBS = -1                  # all CPU cores
TREE_TOLERANCE = 0.005       # fewest trees whose val MSE is within 0.5% of the lowest (as in boosting)

SEARCH_SPACE = {
    "max_depth":        [None, 30, 20, 14],
    "min_samples_leaf": ("logint", 20, 300),
    "max_features":     ["sqrt", 0.33, 0.5],      # share of features tried at each split
    "max_samples":      ("float", 0.2, 0.5),      # share of rows each tree sees (bootstrap)
}


def make_model(params, n_trees=TUNE_TREES, warm=False):
    return RandomForestRegressor(n_estimators=n_trees, bootstrap=True, n_jobs=N_JOBS,
                                 random_state=SEED, warm_start=warm, **params)


def fit(model, X, y):
    return model.fit(to_lib(X), to_lib(encode_target(y)))


def predict(model, X):
    return decode_prediction(model.predict(to_lib(X)))


def grow_and_pick(params, X_tr, y_tr, X_va, y_va):
    """Add trees step by step, score val MSE at each step, keep the smallest good-enough count.

    Returns the model trimmed to that count, the count, the train seconds it took, and the curve.
    """
    model = make_model(params, TREE_STEPS[0], warm=True)
    Xn, yn = to_lib(X_tr), to_lib(encode_target(y_tr))
    curve, seconds, snapshots = [], 0.0, {}
    for n in TREE_STEPS:
        model.set_params(n_estimators=n)
        with Timer() as t:
            model.fit(Xn, yn)
        seconds += t.seconds
        p_va = predict(model, X_va)
        score = mse(y_va, p_va)
        curve.append({"trees": n, "val_MSE": score, "val_MAE": mae(y_va, p_va), "train_seconds_cum": seconds})
        snapshots[n] = seconds
        print(f"  {n:4d} trees  val MSE {score:9.2f}  val MAE {curve[-1]['val_MAE']:7.3f}  ({seconds:6.0f}s so far)")
    curve = pd.DataFrame(curve)
    best = curve.val_MSE.min()
    n_best = int(curve[curve.val_MSE <= best * (1 + TREE_TOLERANCE)].trees.min())
    model.estimators_ = model.estimators_[:n_best]          # drop the extra trees
    model.n_estimators = n_best
    return model, n_best, snapshots[n_best], curve


def main(n_trials):
    # 1. LOAD
    parts, feats = load_data()
    train, val, test = parts["train"], parts["val"], parts["test"]
    train_fit = stratified_sample(train, FINAL_TRAIN_ROWS)
    X_tr, y_tr = xy(train_fit, feats)
    X_va, y_va = xy(val, feats)
    X_te, _ = xy(test, feats)

    # 2. TUNE (fixed TUNE_TREES trees per trial)
    X_ts, y_ts = xy(stratified_sample(train, TUNE_TRAIN_ROWS), feats)
    X_vs, y_vs = xy(stratified_sample(val, TUNE_VAL_ROWS), feats)

    def trial(params):
        m = fit(make_model(params), X_ts, y_ts)
        p_vs = predict(m, X_vs)
        return mse(y_vs, p_vs), {"trees": TUNE_TREES, "val_MAE": mae(y_vs, p_vs)}

    best_params, _, log = random_search(NAME, SEARCH_SPACE, n_trials, trial)

    # 3. TRAIN on all of train, choosing the tree count on val
    print(f"\n[{NAME}] growing the forest on {len(y_tr):,} train rows")
    model, n_trees, train_s, curve = grow_and_pick(best_params, X_tr, y_tr, X_va, y_va)
    (RESULTS / NAME).mkdir(parents=True, exist_ok=True)
    curve.to_csv(RESULTS / NAME / "tree_count_curve.csv", index=False)
    print(f"[{NAME}] chosen: {n_trees} trees (train time for those: {train_s:.0f}s)")

    # 4. VALIDATE
    p_tr = predict(model, X_tr)
    with Timer() as t_pred:
        p_va = predict(model, X_va)

    # 5. TEST
    final, refit_s = model, 0.0
    if REFIT_ON_TRAIN_VAL:
        del model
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
           "train_seconds": train_s, "refit_seconds": refit_s,
           "predict_ms_per_1k_rows": t_pred.seconds / len(y_va) * 1e6, "model_size_MB": size_mb}
    rows = [evaluate(NAME, "train", train_fit, p_tr, eff),
            evaluate(NAME, "val", val, p_va, eff),
            evaluate(NAME, "test", test, p_te, eff)]
    save_outputs(NAME, best_params, log, rows,
                 {"val": prediction_frame(val, p_va), "test": prediction_frame(test, p_te)},
                 feats, final.feature_importances_)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=10)
    main(ap.parse_args().trials)
