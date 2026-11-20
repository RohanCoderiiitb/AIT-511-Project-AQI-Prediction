"""Shared helpers for Phase 3 (model benchmarking).

Every model script imports this file, so all models use exactly the same:
  - data   : phase 2 features.parquet, same train / val / test split
  - target : PM2.5 at t+24 h
  - metrics: MAE, RMSE, R2, MAE on the worst 10% hours, skill vs persistence,
             and for the "Poor or worse" warning (PM2.5 > 90): precision, recall, F1, PR-AUC
  - tuning : random search, scored on the validation year (2019)
  - saving : model file, metrics, predictions, feature importance, one shared benchmark table

Teammates doing Decision Tree / Random Forest / PCA should import this too,
so that the final comparison table is fair (same rows, same metrics).
"""
from pathlib import Path
import json
import os
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

# ------------------------------------------------------------------ settings
HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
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
    """Feature matrix X and target y as float32 numpy arrays (half the memory of float64)."""
    return d[features].to_numpy(dtype=np.float32), d["y"].to_numpy(dtype=np.float32)


def stratified_sample(d, n_rows, seed=SEED):
    """Random rows taken evenly from every station x month, so no station or season is lost."""
    if n_rows is None or len(d) <= n_rows:
        return d
    frac = n_rows / len(d)
    keys = [d["StationId"], d["Datetime"].dt.month]
    return d.groupby(keys, group_keys=False).sample(frac=frac, random_state=seed).reset_index(drop=True)


def encode_target(y):
    """What the model learns. Plain PM2.5 by default, log(1 + PM2.5) if USE_LOG_TARGET."""
    return np.log1p(y) if USE_LOG_TARGET else y


def decode_prediction(p):
    """Turn a model output back into PM2.5 (µg/m³). Negative values are impossible, so clip at 0."""
    p = np.expm1(p) if USE_LOG_TARGET else p
    return np.clip(p, 0, None)


# ------------------------------------------------------------------ metrics
def regression_metrics(y, pred, persistence):
    """All the numbers the brief asks for, for one set of predictions."""
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(pred, dtype=np.float64)
    pers = np.asarray(persistence, dtype=np.float64)
    err = p - y

    mae = np.mean(np.abs(err))
    rmse = np.sqrt(np.mean(err ** 2))
    r2 = 1 - np.sum(err ** 2) / np.sum((y - y.mean()) ** 2)
    top = y >= np.quantile(y, 0.9)                       # the 10% most polluted hours
    mae_top = np.mean(np.abs(err[top]))
    mae_pers = np.mean(np.abs(pers - y))

    true_warn = y > WARN_THRESHOLD                       # was it really Poor or worse?
    pred_warn = p > WARN_THRESHOLD                       # did we warn?
    tp = np.sum(true_warn & pred_warn)
    precision = tp / max(pred_warn.sum(), 1)
    recall = tp / max(true_warn.sum(), 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    pr_auc = average_precision_score(true_warn, p) if true_warn.any() else np.nan

    return {"MAE": mae, "RMSE": rmse, "R2": r2, "MAE_top10pct": mae_top,
            "persistence_MAE": mae_pers, "skill_vs_persistence": 1 - mae / mae_pers,
            "warn_precision": precision, "warn_recall": recall, "warn_F1": f1, "PR_AUC": pr_auc}


def evaluate(name, split, d, pred, extra=None):
    """One row of the results table: model, split, metrics, plus anything extra (timings, size)."""
    row = {"model": name, "split": split, "rows": len(d)}
    row.update(regression_metrics(d["y"].values, pred, d["pm25_lag0"].values))
    row.update(extra or {})
    return row


def mae(y, p):
    return float(np.mean(np.abs(np.asarray(p, dtype=np.float64) - np.asarray(y, dtype=np.float64))))


# ------------------------------------------------------------------ timing
class Timer:
    """with Timer() as t: ...   then t.seconds holds how long the block took."""
    def __enter__(self):
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.seconds = time.perf_counter() - self._t0


# ------------------------------------------------------------------ tuning
def sample_params(space, rng):
    """Draw one random setting from a search space.

    A space entry can be:
      [a, b, c]              pick one of these values
      ("int", lo, hi)        whole number between lo and hi
      ("float", lo, hi)      decimal between lo and hi
      ("log", lo, hi)        decimal, spread evenly on a log scale (good for learning rates)
      ("logint", lo, hi)     whole number on a log scale (good for leaf sizes)
    """
    out = {}
    for k, v in space.items():
        if isinstance(v, list):
            val = v[rng.integers(len(v))]
            out[k] = val.item() if hasattr(val, "item") else val
        elif v[0] == "int":
            out[k] = int(rng.integers(v[1], v[2] + 1))
        elif v[0] == "float":
            out[k] = float(rng.uniform(v[1], v[2]))
        elif v[0] == "log":
            out[k] = float(np.exp(rng.uniform(np.log(v[1]), np.log(v[2]))))
        elif v[0] == "logint":
            out[k] = int(round(np.exp(rng.uniform(np.log(v[1]), np.log(v[2])))))
        else:
            raise ValueError(f"unknown search-space entry {k}: {v}")
    return out


def random_search(name, space, n_trials, run_trial, seed=SEED):
    """Try n_trials random settings. run_trial(params) must return (val_MAE, extra_info_dict).

    Returns the best params, its extra info, and a log of every trial.
    """
    rng = np.random.default_rng(seed)
    log, best = [], None
    print(f"\n[{name}] tuning: {n_trials} random trials")
    for i in range(n_trials):
        params = sample_params(space, rng)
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
    """Save the fitted model; return its size on disk in MB (needed for efficiency analysis)."""
    out = RESULTS / name
    out.mkdir(parents=True, exist_ok=True)
    path = out / "model.joblib"
    joblib.dump(model, path, compress=3)
    return path.stat().st_size / 1e6


def prediction_frame(d, pred):
    """Predictions next to the truth and persistence, kept for error analysis and the UI."""
    return pd.DataFrame({"StationId": d["StationId"].values, "City": d["City"].values,
                         "Datetime": d["Datetime"].values, "y": d["y"].values,
                         "pred": np.asarray(pred, dtype=np.float32),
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
        (pd.DataFrame({"feature": features, "importance": importances})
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