"""XGBoost: forecast PM2.5 24 hours ahead.

Stages
  1. Load      train (2015-18) / val (2019) / test (2020 H1) as torch tensors
  2. Tune      random search on a sample of train, scored on a sample of val
  3. Train     best settings on ALL of train; early stopping on val picks the number of trees
  4. Validate  score on the full 2019 validation year
  5. Test      (optionally) retrain on train + val, then score 2020 H1 exactly once
  6. Report    metrics, timings, model size, feature importance, predictions

Trains on an NVIDIA GPU automatically if PyTorch can see one (device="cuda"), otherwise CPU.

Run:   python 03_xgboost.py              (20 tuning trials)
       python 03_xgboost.py --trials 3   (quick try)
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
import xgboost as xgb

# =================================================================== settings shared by all boosting scripts
# Keep these IDENTICAL in all five boosting files so the benchmark stays fair.
HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent.parent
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
    """Try n_trials random settings. run_trial(params) must return (val_MAE, extra_info_dict).

    Returns the best params, its extra info, and a log of every trial.
    """
    gen = torch.Generator().manual_seed(seed)
    log, best = [], None
    print(f"\n[{name}] tuning: {n_trials} random trials")
    for i in range(n_trials):
        params = sample_params(space, gen)
        with Timer() as t:
            score, extra = run_trial(params)
        log.append({"trial": i, **params, **extra, "val_MAE": score, "seconds": round(t.seconds, 1)})
        flag = ""
        if best is None or score < best[0]:
            best, flag = (score, params, extra), "  <- best so far"
        print(f"  trial {i:2d}  val MAE {score:7.3f}  ({t.seconds:5.1f}s){flag}")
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


def save_learning_curve(name, val_curve, n_trees):
    """Val error after each tree of the 2015-18 model -> results/<name>/learning_curve.csv (for plots.py).

    The error is in the units the model learns in: µg/m³, or log units if USE_LOG_TARGET is True.
    """
    out = RESULTS / name
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"trees": np.arange(1, len(val_curve) + 1), "val_MAE": np.asarray(val_curve, dtype=float),
                  "chosen": np.arange(1, len(val_curve) + 1) == n_trees,
                  "log_units": USE_LOG_TARGET}).to_csv(out / "learning_curve.csv", index=False)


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
    pd.DataFrame(tuning_log).sort_values("val_MAE").to_csv(out / "tuning_trials.csv", index=False)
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
NAME = "XGBoost"
MAX_ROUNDS = 5000      # upper limit on trees; early stopping chooses the real number
EARLY_STOP = 100       # stop when val MAE has not improved for this many trees

SEARCH_SPACE = {
    "learning_rate":    ("log", 0.02, 0.2),    # how big a step each new tree takes
    "max_depth":        ("int", 4, 10),        # how many questions each tree may ask in a row
    "min_child_weight": ("log", 1, 100),       # smallest allowed leaf (bigger = simpler trees)
    "subsample":        ("float", 0.6, 1.0),   # share of rows each tree sees
    "colsample_bytree": ("float", 0.5, 1.0),   # share of features each tree sees
    "reg_lambda":       ("log", 0.1, 20),      # L2 penalty on leaf values
    "gamma":            ("float", 0.0, 5.0),   # minimum improvement needed to make a split
}


def make_model(params, n_rounds=MAX_ROUNDS, early_stop=True):
    return xgb.XGBRegressor(
        n_estimators=n_rounds, tree_method="hist", device="cuda" if HAS_CUDA else "cpu",
        objective="reg:squarederror", eval_metric="mae",
        early_stopping_rounds=EARLY_STOP if early_stop else None,
        n_jobs=-1, random_state=SEED, **params)


def fit(model, X, y, X_val=None, y_val=None):
    Xn, yn = to_lib(X), to_lib(encode_target(y))
    if X_val is None:
        model.fit(Xn, yn, verbose=False)
    else:
        model.fit(Xn, yn, eval_set=[(to_lib(X_val), to_lib(encode_target(y_val)))], verbose=False)
    return model


def predict(model, X):
    return decode_prediction(model.predict(to_lib(X)))   # best tree count after early stopping


def main(n_trials):
    # 1. LOAD ------------------------------------------------------------------
    parts, feats = load_data()
    train, val, test = parts["train"], parts["val"], parts["test"]
    X_tr, y_tr = xy(train, feats)
    X_va, y_va = xy(val, feats)
    X_te, _ = xy(test, feats)

    # 2. TUNE ------------------------------------------------------------------
    X_ts, y_ts = xy(stratified_sample(train, TUNE_TRAIN_ROWS), feats)
    X_vs, y_vs = xy(stratified_sample(val, TUNE_VAL_ROWS), feats)

    def trial(params):
        m = fit(make_model(params), X_ts, y_ts, X_vs, y_vs)
        return mae(y_vs, predict(m, X_vs)), {"trees": m.best_iteration + 1}

    best_params, _, log = random_search(NAME, SEARCH_SPACE, n_trials, trial)

    # 3. TRAIN on all of train ---------------------------------------------------
    with Timer() as t_train:
        model = fit(make_model(best_params), X_tr, y_tr, X_va, y_va)
    n_trees = model.best_iteration + 1
    save_learning_curve(NAME, model.evals_result()["validation_0"]["mae"], n_trees)
    print(f"\n[{NAME}] trained on {len(y_tr):,} rows in {t_train.seconds:.0f}s, {n_trees} trees")

    # 4. VALIDATE ---------------------------------------------------------------
    p_tr = predict(model, X_tr)
    with Timer() as t_pred:
        p_va = predict(model, X_va)

    # 5. TEST -------------------------------------------------------------------
    final, refit_s = model, 0.0
    if REFIT_ON_TRAIN_VAL:
        X_all, y_all = join(X_tr, X_va), join(y_tr, y_va)
        with Timer() as t_refit:
            final = fit(make_model(best_params, n_trees, early_stop=False), X_all, y_all)
        refit_s = t_refit.seconds
        del X_all, y_all
    p_te = predict(final, X_te)

    # 6. REPORT -----------------------------------------------------------------
    size_mb = save_model(final, NAME)                 # final model only (2015-19)
    save_metadata(NAME, feats, best_params, n_trees)
    eff = {"n_trees": n_trees, "device": "cuda" if HAS_CUDA else "cpu",
           "train_seconds": t_train.seconds, "refit_seconds": refit_s,
           "predict_ms_per_1k_rows": t_pred.seconds / len(y_va) * 1e6, "model_size_MB": size_mb}
    rows = [evaluate(NAME, "train", train, p_tr, eff),
            evaluate(NAME, "val", val, p_va, eff),
            evaluate(NAME, "test", test, p_te, eff)]
    save_outputs(NAME, best_params, log, rows,
                   {"val": prediction_frame(val, p_va), "test": prediction_frame(test, p_te)},
                   feats, final.feature_importances_)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=20)
    main(ap.parse_args().trials)
