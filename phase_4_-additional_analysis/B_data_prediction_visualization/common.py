"""Load Phase 2 observations and align Phase 3 forecasts for the 24-hour task."""

import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
PROJECT = Path(os.environ.get("PROJECT_ROOT", HERE.parents[1]))
PREP = PROJECT / "phase 2 - preprocessing"
PHASE3 = PROJECT / "phase_3_-model_benchmarking"
FEATURES_FILE = Path(os.environ.get("FEATURES_FILE", PREP / "data/features.parquet"))
FORECAST_DIRS = {
    "AdaBoost": PHASE3 / "boosting/results/AdaBoost",
    "HistGradientBoosting": PHASE3 / "boosting/results/HistGradientBoosting",
    "XGBoost": PHASE3 / "boosting/results/XGBoost",
    "LightGBM": PHASE3 / "boosting/results/LightGBM",
    "CatBoost": PHASE3 / "boosting/results/CatBoost",
    "RandomForest": PHASE3 / "trees_and_pca/results/RandomForest",
}
MODELS = ["AdaBoost", "HistGradientBoosting", "XGBoost", "LightGBM", "CatBoost", "DecisionTree", "RandomForest", "Ridge", "PCA+Ridge"]
BASELINES = ["Persistence", "Climatology"]
KEY = ["StationId", "Datetime"]  # Datetime is the forecast issue time (IST).
WARNING = 90.0  # Project warning on hourly PM2.5 in µg/m³.


def read_split(split, columns):
    if not FEATURES_FILE.is_file():
        raise FileNotFoundError(f"Build the Phase 2 feature table or set FEATURES_FILE: {FEATURES_FILE}")
    columns = list(dict.fromkeys(KEY + ["City", "y"] + list(columns)))
    data = pd.read_parquet(FEATURES_FILE, columns=columns, filters=[("split", "==", split)])
    if data.empty:
        raise ValueError(f"No observations for split {split!r}")
    return data.set_index(KEY, verify_integrity=True)


def saved_forecast(model, split, frame):
    path = FORECAST_DIRS[model] / f"predictions_{split}.parquet"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {model} forecasts: {path}. See the Phase 4 README for the producer.")
    saved = pd.read_parquet(path, columns=KEY + ["y", "persistence", "pred"])
    saved = saved.set_index(KEY, verify_integrity=True)
    # Reindex by station and issue time. A file with the right length can still be shuffled or stale.
    if len(saved) != len(frame) or not frame.index.isin(saved.index).all():
        raise ValueError(f"{path.name} for {model} covers different station-hours than Phase 2")
    saved = saved.reindex(frame.index)
    if not (np.array_equal(saved.y, frame.y) and np.array_equal(saved.persistence, frame.Persistence)):
        raise ValueError(f"Targets or persistence readings disagree with Phase 2 in {path}")
    return saved.pred


def climatology(train, evaluation):
    # Use the train-period seasonal mean, pooling by city and then network for unseen groups.
    train = train.reset_index()
    evaluation = evaluation.reset_index()
    for data in (train, evaluation):
        data["hour"] = data.Datetime.dt.hour  # A 24-hour horizon preserves the clock hour.
    forecast = pd.Series(np.nan, index=evaluation.index)
    for region in (["StationId"], ["City"], []):
        keys = region + ["month", "hour"]  # Phase 2's month already refers to the target date.
        means = train.groupby(keys, observed=True).y.mean()
        forecast = forecast.fillna(evaluation.join(means.rename("mean"), on=keys)["mean"])
    return forecast.to_numpy()


def collect_forecasts(models, splits):
    ridge_models = [m for m in models if m in ("Ridge", "PCA+Ridge")]
    features = pd.read_csv(PREP / "tables/feature_list.csv").feature.tolist()
    if ridge_models:
        ridge_alpha = json.loads((PHASE3 / "pca/tables/ridge_alpha.json").read_text())
    history_columns = ["month"] + (features if ridge_models else [])
    train = read_split("train", history_columns)
    # Same protocol as Phase 3: validation uses 2015–18; the single 2020 test uses 2015–19.
    history = {"val": train}
    if "test" in splits:
        history["test"] = pd.concat([train, read_split("val", history_columns)])
    frames = {}
    for split in splits:
        fit_data = history[split]
        estimators = {}
        # Scaling, PCA and Ridge are all fitted on the history for this split only.
        # alpha is the value Phase 3 tuned on 2019 validation MSE for that feature set.
        for name in ridge_models:
            steps = [StandardScaler()]
            if name == "PCA+Ridge":
                steps.append(PCA(n_components=0.95, random_state=42))
            alpha = ridge_alpha["PCA95" if name == "PCA+Ridge" else "Raw"]
            estimators[name] = make_pipeline(*steps, Ridge(alpha=alpha)).fit(fit_data[features], fit_data.y)
        if "DecisionTree" in models:
            # Only the test tree was refitted on the 2019 validation observations.
            filename = {"val": "decision_tree_val.joblib", "test": "decision_tree.joblib"}[split]
            estimators["DecisionTree"] = joblib.load(PHASE3 / "decision_tree" / filename)
        columns = features if estimators else ["month", "pm25_lag0"]
        data = read_split(split, columns)
        frame = data[["City", "y"]].copy()
        frame["Persistence"] = data.pm25_lag0
        frame["Climatology"] = climatology(fit_data[["City", "month", "y"]], data[["City", "month"]])
        for model in models:
            if model in FORECAST_DIRS:
                frame[model] = saved_forecast(model, split, frame)
            else:
                estimator = estimators[model]
                frame[model] = estimator.predict(data[estimator.feature_names_in_])
        if not np.isfinite(frame[["y"] + models + BASELINES]).all().all():
            raise ValueError(f"Missing or infinite values in {split} observations or forecasts")
        frames[split] = frame.reset_index()
    return frames


def score_forecasts(frame, models, split):
    actual = frame.y.to_numpy(dtype=float)
    # Define extreme hours from observations once, giving every model the same cases.
    extreme = actual >= np.quantile(actual, 0.90)
    warned = actual > WARNING
    baseline_mae = np.abs(frame.Persistence - actual).mean()
    rows = []
    for model in models:
        forecast = frame[model].to_numpy(dtype=float)
        error = forecast - actual
        mae = np.abs(error).mean()
        precision, recall, f1, _ = precision_recall_fscore_support(
            warned, forecast > WARNING, average="binary", zero_division=0
        )
        rows.append({
            "split": split,
            "model": model,
            "rows": len(frame),
            "MAE": mae,
            "RMSE": np.sqrt(np.mean(error**2)),
            "R2": r2_score(actual, forecast),
            "MAE_top10pct": np.abs(error[extreme]).mean(),
            "skill_vs_persistence": 1 - mae / baseline_mae if baseline_mae else np.nan,
            "warning_share": warned.mean(),
            "precision": precision,
            "recall": recall,
            "F1": f1,
            "average_precision": average_precision_score(warned, forecast) if warned.any() else np.nan,
        })
    return pd.DataFrame(rows)
