"""Shared code for the Phase 4 analyses (B, C, D). The same file is copied into every experiment folder.

What lives here
  * paths to the Phase 2 feature table and the Phase 3 results
  * data loading (one split at a time, so memory stays low)
  * the project metrics, identical in definition to phase 3's regression_metrics()
  * a model registry that rebuilds every Phase 3 model from its SAVED tuned settings
    (best_params.json + tree count in metadata.json). Nothing is re-tuned here.
  * the persistence and climatology baselines, and a shared plot style

Task (unchanged): PM2.5 at t + 24 h, hourly, per CPCB station, regression.
Splits: train 2015-18, val 2019, test 2020 H1 (24 h gap before val and test).
"""
from __future__ import annotations

import json
import os
import platform
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

# =========================================================================== paths
HERE = Path(__file__).resolve().parent                  # the experiment folder
PROJECT = Path(os.environ.get("PROJECT_ROOT", HERE.parent.parent))   # repo root
PREP = PROJECT / "phase 2 - preprocessing"
FEATURES_FILE = Path(os.environ.get("FEATURES_FILE", PREP / "data" / "features.parquet"))
FEATURE_LIST = PREP / "tables" / "feature_list.csv"
BASELINES_FILE = PREP / "tables" / "baselines.csv"
PHASE3 = PROJECT / "phase_3_-model_benchmarking"
BOOST_RESULTS = PHASE3 / "boosting" / "results"
RF_RESULTS = PHASE3 / "trees_and_pca" / "results" / "RandomForest"
DT_DIR = PHASE3 / "decision_tree"
PCA_TABLES = PHASE3 / "pca" / "tables"

NON_FEATURES = ["StationId", "City", "Datetime", "y", "split"]
WARN_THRESHOLD = 90.0            # "Poor or worse" PM2.5, µg/m³ (CPCB band), applied per hour
SEED = 42
ID_COLS = ["StationId", "City", "Datetime"]

# CPCB PM2.5 bands (µg/m³, 24 h standard; applied per hour here, as in phase 2)
BANDS = [(0, 30, "Good"), (30, 60, "Satisfactory"), (60, 90, "Moderate"),
         (90, 120, "Poor"), (120, 250, "Very poor"), (250, np.inf, "Severe")]


# =========================================================================== data
def check_features_file():
    if not FEATURES_FILE.exists():
        raise SystemExit(
            f"Feature table not found: {FEATURES_FILE}\n"
            "Run the phase 2 scripts first (they write 'phase 2 - preprocessing/data/features.parquet'),\n"
            "or point to it with:  FEATURES_FILE=/path/to/features.parquet python <script>.py")


def feature_names() -> list[str]:
    """The 93 model inputs, in the order the Phase 3 models were trained with."""
    for meta in [BOOST_RESULTS / "LightGBM" / "metadata.json", RF_RESULTS / "metadata.json"]:
        if meta.exists():
            return json.loads(meta.read_text())["features"]
    if FEATURE_LIST.exists():
        return pd.read_csv(FEATURE_LIST)["feature"].tolist()
    import pyarrow.parquet as pq
    return [c for c in pq.read_schema(FEATURES_FILE).names if c not in NON_FEATURES]


def feature_groups() -> dict[str, str]:
    """feature -> group name (phase 2 tables/feature_list.csv)."""
    if FEATURE_LIST.exists():
        fl = pd.read_csv(FEATURE_LIST)
        return dict(zip(fl["feature"], fl["group"]))
    return {}


def load_split(split: str, columns: list[str] | None = None) -> pd.DataFrame:
    """One split of the feature table ('train', 'val', 'test'). Gap rows are never loaded."""
    check_features_file()
    cols = None if columns is None else list(dict.fromkeys(ID_COLS + ["y"] + list(columns)))
    d = pd.read_parquet(FEATURES_FILE, columns=cols, filters=[("split", "==", split)])
    d["Datetime"] = pd.to_datetime(d["Datetime"])
    return d.reset_index(drop=True)


def load_parts(splits=("train", "val", "test"), columns=None) -> dict[str, pd.DataFrame]:
    parts = {s: load_split(s, columns) for s in splits}
    for s, d in parts.items():
        print(f"  {s:5s}: {len(d):>9,} rows  {d.Datetime.min():%Y-%m-%d} -> {d.Datetime.max():%Y-%m-%d}"
              f"  stations {d.StationId.nunique()}")
    return parts


def matrix(d: pd.DataFrame, features: list[str]) -> np.ndarray:
    return np.ascontiguousarray(d[features].to_numpy(dtype=np.float32))


def stratified_sample(d: pd.DataFrame, n_rows: int | None, seed: int = SEED) -> pd.DataFrame:
    """Same rule as phase 3: equal share from every station x month, so no station or season is lost."""
    if not n_rows or len(d) <= n_rows:
        return d
    frac = n_rows / len(d)
    keys = [d["StationId"], d["Datetime"].dt.month]
    return d.groupby(keys, group_keys=False).sample(frac=frac, random_state=seed).reset_index(drop=True)


# =========================================================================== metrics
def regression_metrics(y, pred, persistence=None) -> dict:
    """Same definitions as phase 3 regression_metrics() (MAE, RMSE, R2, top-10% MAE, skill, warning
    precision/recall/F1, PR-AUC), plus bias and MAE on the top-1% hours."""
    from sklearn.metrics import average_precision_score
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(pred, dtype=np.float64)
    err = p - y
    out = {"rows": int(len(y)), "MAE": np.abs(err).mean(), "RMSE": np.sqrt((err ** 2).mean()),
           "R2": 1 - (err ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-12), "bias": err.mean()}
    top10, top1 = y >= np.quantile(y, 0.9), y >= np.quantile(y, 0.99)
    out["MAE_top10pct"] = np.abs(err[top10]).mean()
    out["MAE_top1pct"] = np.abs(err[top1]).mean()
    if persistence is not None:
        pm = np.abs(np.asarray(persistence, dtype=np.float64) - y).mean()
        out["persistence_MAE"] = pm
        out["skill_vs_persistence"] = 1 - out["MAE"] / pm
    tw, pw = y > WARN_THRESHOLD, p > WARN_THRESHOLD
    tp = (tw & pw).sum()
    prec, rec = tp / max(pw.sum(), 1), tp / max(tw.sum(), 1)
    out.update(warn_precision=prec, warn_recall=rec, warn_F1=2 * prec * rec / max(prec + rec, 1e-12),
               PR_AUC=average_precision_score(tw, p) if 0 < tw.sum() < len(tw) else np.nan)
    return {k: (float(v) if not isinstance(v, int) else v) for k, v in out.items()}


def band_of(values) -> pd.Categorical:
    edges = [b[0] for b in BANDS] + [np.inf]
    return pd.cut(np.asarray(values), bins=edges, labels=[b[2] for b in BANDS], right=True, include_lowest=True)


# =========================================================================== baselines
def persistence(d: pd.DataFrame) -> np.ndarray:
    """'PM2.5 at t+24h equals PM2.5 now' (phase 2 definition)."""
    return d["pm25_lag0"].to_numpy(dtype=np.float32)


def climatology(train: pd.DataFrame, d: pd.DataFrame) -> np.ndarray:
    """Phase 2 climatology: train-period mean of y for station x month x hour of the target time,
    falling back to city x month x hour, then month x hour."""
    tr = train[["StationId", "City", "month", "y"]].assign(hour=train["Datetime"].dt.hour)
    q = d[["StationId", "City", "month"]].assign(hour=d["Datetime"].dt.hour)
    out = pd.Series(np.nan, index=q.index)
    for keys in (["StationId", "month", "hour"], ["City", "month", "hour"], ["month", "hour"]):
        m = tr.groupby(keys)["y"].mean().rename("_c")
        out = out.fillna(pd.Series(q[keys].merge(m, left_on=keys, right_index=True, how="left")["_c"].values,
                                   index=q.index))
    return out.to_numpy(dtype=np.float32)


# =========================================================================== model registry
# Same nine models as Phase 4 B: the five boosting models, the decision tree, the random forest, and Ridge on
# the raw features and on PCA components (the phase 3 pca/ benchmark).
MODEL_ORDER = ["AdaBoost", "HistGradientBoosting", "XGBoost", "LightGBM", "CatBoost",
               "DecisionTree", "RandomForest", "Ridge", "PCA+Ridge"]
SHORT = {"HistGradientBoosting": "HistGB", "DecisionTree": "DecisionTree", "RandomForest": "RandomForest",
         "PCA+Ridge": "PCA+Ridge"}
# Phase 3 palette for the five boosting models (plots.py), extended with further slots of the same palette.
COLOR = dict(zip(MODEL_ORDER, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4",
                               "#008a17", "#6a4ce2", "#ec4647", "#8a5a14"]))
MARKER = dict(zip(MODEL_ORDER, ["o", "s", "D", "^", "v", "P", "X", "*", "h"]))
BASE = "#8a8984"                                   # baselines are always neutral grey
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e6e5e0", "#fcfcfb"

# Phase 3 protocol: AdaBoost is single-threaded and trains on a 300k stratified sample (01_adaboost.py).
MODEL_ROW_CAP = {"AdaBoost": 300_000}


def _read_json(path: Path, producer: str) -> dict:
    """A phase 3 result file. Required: there are no hard-coded fallback settings, so D always uses the
    settings of the latest phase 3 run (all selected on 2019 validation MSE)."""
    if not path.exists():
        raise SystemExit(f"{path} not found: run {producer} first")
    return json.loads(path.read_text())


def model_config(name: str) -> dict:
    """Tuned settings of a model, read from the phase 3 result files. Nothing is re-tuned here.

    boosting      boosting/results/<model>/metadata.json   best_params + n_trees (val MSE, 0.5% tree rule)
    RandomForest  trees_and_pca/results/RandomForest/metadata.json
    DecisionTree  decision_tree/best_params.json            max_depth, min_samples_leaf
    Ridge         pca/tables/ridge_alpha.json               alpha for the raw features ("Raw")
    PCA+Ridge     pca/tables/ridge_alpha.json               alpha for PCA keeping 95% of the variance ("PCA95")
                  pca/tables/explained_variance.csv         number of components: phase 3 picks it ONCE on 2015-18
                                                            (first k reaching 95% of the variance) and keeps it fixed
    """
    if name == "DecisionTree":
        f = DT_DIR / "best_params.json"
        p = _read_json(f, "phase_3_-model_benchmarking/decision_tree/decision_tree.py")
        params = {"max_depth": p["max_depth"], "min_samples_leaf": p["min_samples_leaf"]}
        return {"params": params, "n_trees": 1, "use_log_target": False, "source": str(f.relative_to(PROJECT))}
    if name in ("Ridge", "PCA+Ridge"):
        f = PCA_TABLES / "ridge_alpha.json"
        a = _read_json(f, "phase_3_-model_benchmarking/pca/run_pca_analysis.py")
        params = {"alpha": float(a["PCA95" if name == "PCA+Ridge" else "Raw"])}
        if name == "PCA+Ridge":
            params["n_components"] = pca95_components()
        return {"params": params, "n_trees": 1, "use_log_target": False, "source": str(f.relative_to(PROJECT))}
    f = RF_RESULTS / "metadata.json" if name == "RandomForest" else BOOST_RESULTS / name / "metadata.json"
    m = _read_json(f, f"the phase 3 script for {name}")
    return {"params": dict(m["best_params"]), "n_trees": int(m["n_trees"]),
            "use_log_target": bool(m.get("use_log_target")), "source": str(f.relative_to(PROJECT))}


def pca95_components() -> int:
    """Phase 3's fixed PCA size: the first k whose cumulative explained variance (StandardScaler + PCA fitted on
    2015-18) reaches 95%, the same rule as run_pca_analysis.py. Phase 3 uses this k for every later fit, including
    the 2015-19 refit, so D does too instead of re-counting on each training set."""
    f = PCA_TABLES / "explained_variance.csv"
    if not f.exists():
        raise SystemExit(f"{f} not found: run phase_3_-model_benchmarking/pca/run_pca_analysis.py first")
    ev = pd.read_csv(f)
    return int(np.argmax(ev["Explained_Variance_Ratio"].cumsum().to_numpy() >= 0.95) + 1)


def cuda_available() -> bool:
    """Phase 3 trained XGBoost and CatBoost on CUDA when PyTorch saw a GPU; D does the same."""
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def build_estimator(name: str, cfg: dict | None = None, n_jobs: int = -1, use_gpu: bool = False,
                    seed: int = SEED, n_trees: int | None = None):
    """Unfitted estimator with the tuned Phase 3 settings (same constructor arguments as phase 3)."""
    cfg = cfg or model_config(name)
    p, n = dict(cfg["params"]), int(n_trees or cfg["n_trees"])
    if name == "DecisionTree":
        from sklearn.tree import DecisionTreeRegressor
        return DecisionTreeRegressor(random_state=seed, **p)
    if name == "RandomForest":
        from sklearn.ensemble import RandomForestRegressor
        return RandomForestRegressor(n_estimators=n, bootstrap=True, n_jobs=n_jobs, random_state=seed, **p)
    if name == "AdaBoost":
        from sklearn.ensemble import AdaBoostRegressor
        from sklearn.tree import DecisionTreeRegressor
        p.pop("n_estimators", None)                        # the tree count is n_trees (metadata.json)
        tree = DecisionTreeRegressor(max_depth=p.pop("max_depth"), min_samples_leaf=p.pop("min_samples_leaf"),
                                     random_state=seed)
        return AdaBoostRegressor(estimator=tree, n_estimators=n, random_state=seed, **p)
    if name == "HistGradientBoosting":
        from sklearn.ensemble import HistGradientBoostingRegressor
        return HistGradientBoostingRegressor(loss="squared_error", max_iter=n, early_stopping=False,
                                             random_state=seed, **p)
    if name == "XGBoost":
        import xgboost as xgb
        return xgb.XGBRegressor(n_estimators=n, tree_method="hist", device="cuda" if use_gpu else "cpu",
                                objective="reg:squarederror", n_jobs=n_jobs, random_state=seed, **p)
    if name == "LightGBM":
        import lightgbm as lgb
        return lgb.LGBMRegressor(n_estimators=n, objective="regression", subsample_freq=1,
                                 importance_type="gain", n_jobs=n_jobs, random_state=seed, verbose=-1, **p)
    if name == "CatBoost":
        from catboost import CatBoostRegressor
        return CatBoostRegressor(iterations=n, loss_function="RMSE", bootstrap_type="Bernoulli",
                                 task_type="GPU" if use_gpu else "CPU", random_seed=seed,
                                 thread_count=n_jobs, verbose=False, allow_writing_files=False, **p)
    if name in ("Ridge", "PCA+Ridge"):
        # As in phase 3 pca/: StandardScaler (+ PCA with phase 3's fixed 95%-variance component count) fitted on
        # the training rows only, then Ridge with the alpha phase 3 tuned on 2019 validation MSE.
        from sklearn.decomposition import PCA
        from sklearn.linear_model import Ridge
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        steps = [StandardScaler()]
        if name == "PCA+Ridge":                            # fixed phase 3 component count (pca95_components)
            steps.append(PCA(n_components=p["n_components"], random_state=seed))
        return make_pipeline(*steps, Ridge(alpha=p["alpha"]))
    raise KeyError(name)


class Forecaster:
    """A fitted model + what is needed to use it (features, log-target flag). Predictions are clamped at 0."""

    def __init__(self, name, estimator, features, use_log_target=False):
        self.name, self.estimator, self.features, self.use_log_target = name, estimator, features, use_log_target
        self.train_rows = None

    def fit(self, X, y):
        y = np.asarray(y, dtype=np.float32)
        self.estimator.fit(X, np.log1p(y) if self.use_log_target else y)
        self.train_rows = len(y)
        return self

    def predict(self, X):
        p = np.asarray(self.estimator.predict(X), dtype=np.float32)
        return np.clip(np.expm1(p) if self.use_log_target else p, 0, None)

    def predict_df(self, d):
        return self.predict(matrix(d, self.features))


def train_forecaster(name, train_df, features, *, row_cap=None, seed=SEED, n_jobs=-1, use_gpu=False,
                     sample_seed=SEED, cfg=None, verbose=True):
    """Fit one model with its tuned settings on train_df. Row caps: the model's own phase 3 cap (AdaBoost
    300k) and, if given, row_cap; the smaller one wins. Returns (Forecaster, info)."""
    cfg = cfg or model_config(name)
    caps = [c for c in (MODEL_ROW_CAP.get(name), row_cap) if c]
    d = stratified_sample(train_df, min(caps) if caps else None, seed=sample_seed)
    X, y = matrix(d, features), d["y"].to_numpy(np.float32)
    f = Forecaster(name, build_estimator(name, cfg, n_jobs=n_jobs, use_gpu=use_gpu, seed=seed),
                   features, cfg.get("use_log_target", False))
    t0 = time.perf_counter()
    f.fit(X, y)
    secs = time.perf_counter() - t0
    if verbose:
        print(f"    trained {name:22s} on {len(y):>9,} rows in {secs:7.1f}s")
    return f, {"model": name, "train_rows": len(y), "train_seconds": secs, "params_source": cfg["source"],
               "n_trees": cfg["n_trees"], "params": cfg["params"], "device": "cuda" if use_gpu else "cpu"}


def cached_forecaster(path: Path, name, train_df, features, **kw):
    """train_forecaster, but reuse a model saved at `path` from an earlier run (makes long runs resumable)."""
    path = Path(path)
    info_file = path.with_suffix(".json")
    if path.exists() and info_file.exists():
        info = json.loads(info_file.read_text())
        cfg = kw.get("cfg") or model_config(name)
        # only reuse a cached model if it was trained with the current phase 3 settings
        if info.get("n_trees") == cfg["n_trees"] and info.get("params") == json.loads(json.dumps(cfg["params"])):
            return joblib.load(path), info
        print(f"    {name}: phase 3 settings changed since this model was cached -> retraining")
    f, info = train_forecaster(name, train_df, features, **kw)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(f, path)
    info_file.write_text(json.dumps(info, indent=2))
    return f, info


def available_models(requested=None) -> list[str]:
    """Models whose libraries are installed (all nine by default)."""
    import importlib.util
    need = {"XGBoost": "xgboost", "LightGBM": "lightgbm", "CatBoost": "catboost"}
    names = requested or MODEL_ORDER
    out = []
    for n in names:
        if n not in MODEL_ORDER:
            raise SystemExit(f"unknown model {n}; choose from {MODEL_ORDER}")
        if n in need and importlib.util.find_spec(need[n]) is None:
            print(f"  ! {n} skipped: library '{need[n]}' not installed")
            continue
        out.append(n)
    return out


# =========================================================================== environment
def environment_info() -> dict:
    from importlib.metadata import PackageNotFoundError, version
    info = {"platform": platform.platform(), "machine": platform.machine(), "processor": platform.processor(),
            "python": platform.python_version(), "logical_cpus": os.cpu_count()}
    try:
        import psutil
        info["ram_GB"] = round(psutil.virtual_memory().total / 1e9, 1)
        info["physical_cpus"] = psutil.cpu_count(logical=False)
    except ImportError:
        pass
    for pkg in ["numpy", "pandas", "scikit-learn", "xgboost", "lightgbm", "catboost", "matplotlib"]:
        try:
            info[pkg] = version(pkg)
        except PackageNotFoundError:
            pass
    info["features_file"] = str(FEATURES_FILE)
    info["run_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    return info


# =========================================================================== plotting
def setup_plots():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": INK2, "axes.titlecolor": INK, "text.color": INK,
        "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
        "axes.axisbelow": True, "font.size": 9, "axes.titlesize": 10, "lines.linewidth": 2,
        "legend.frameon": False, "axes.titlelocation": "left",
    })
    return plt


def save_fig(fig, path: Path):
    import matplotlib.pyplot as plt
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  saved", path.relative_to(HERE))


def save_table(df: pd.DataFrame, path: Path, **kw):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=kw.pop("index", False), **kw)
    print("  saved", path.relative_to(HERE))


def short(name: str) -> str:
    return SHORT.get(name, name)
