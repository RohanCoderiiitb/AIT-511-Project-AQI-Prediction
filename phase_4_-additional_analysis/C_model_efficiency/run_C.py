"""Compare Phase 3 model accuracy and CPU resource usage on the same machine."""
import argparse
import copy
import json
import os
import platform
import tempfile
import threading
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.decomposition import PCA
from sklearn.ensemble import AdaBoostRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from threadpoolctl import threadpool_limits
from xgboost import XGBRegressor

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
P3 = ROOT / "phase_3_-model_benchmarking"
PREP = ROOT / "phase 2 - preprocessing"
MODELS = ["DecisionTree", "RandomForest", "AdaBoost", "HistGradientBoosting", "XGBoost",
          "LightGBM", "CatBoost", "PCA+LightGBM", "Ridge", "PCA+Ridge"]


def settings(path):
    return json.loads(path.read_text())


def estimator(name, jobs):
    if name == "DecisionTree":
        return DecisionTreeRegressor(random_state=42, **settings(P3 / "decision_tree/best_params.json"))
    pca = name.startswith("PCA+")
    base = name.split("+")[-1]
    if base == "Ridge":
        alpha = settings(P3 / "pca/tables/ridge_alpha.json")["PCA95" if pca else "Raw"]
        model = Ridge(alpha=alpha)
    else:
        folder = "trees_and_pca" if base == "RandomForest" else "boosting"
        meta = settings(P3 / folder / "results" / base / "metadata.json")
        if meta["use_log_target"]:
            raise ValueError(f"{name} requires a log-target transformation")
        params, n = meta["best_params"].copy(), meta["n_trees"]
        if base == "AdaBoost":
            tree = DecisionTreeRegressor(random_state=42, max_depth=params.pop("max_depth"),
                                        min_samples_leaf=params.pop("min_samples_leaf"))
            model = AdaBoostRegressor(estimator=tree, n_estimators=n, random_state=42, **params)
        elif base == "HistGradientBoosting":
            model = HistGradientBoostingRegressor(max_iter=n, early_stopping=False, random_state=42, **params)
        elif base == "RandomForest":
            model = RandomForestRegressor(n_estimators=n, n_jobs=jobs, random_state=42, **params)
        elif base == "CatBoost":
            model = CatBoostRegressor(iterations=n, bootstrap_type="Bernoulli", thread_count=jobs,
                                      random_seed=42, verbose=False, allow_writing_files=False, **params)
        elif base == "XGBoost":
            model = XGBRegressor(n_estimators=n, tree_method="hist", n_jobs=jobs, random_state=42, **params)
        else:
            model = LGBMRegressor(n_estimators=n, subsample_freq=1, n_jobs=jobs, random_state=42,
                                  verbosity=-1, **params)
    if pca:
        return make_pipeline(StandardScaler(), PCA(n_components=.95, random_state=42), model)
    return make_pipeline(StandardScaler(), model) if base == "Ridge" else model


def fit(name, jobs, X, y):
    model = estimator(name, jobs)
    start = time.perf_counter()
    model.fit(X, y)
    return model, time.perf_counter() - start


def timed_prediction(model, X):
    model.predict(X[:1])
    times = []
    for _ in range(3):
        start = time.perf_counter()
        pred = np.maximum(model.predict(X), 0)
        times.append(time.perf_counter() - start)
    return pred, 1e6 * np.median(times) / len(X)


def metrics(y, pred):
    error = y - pred
    return dict(mae=np.mean(abs(error)), rmse=np.sqrt(np.mean(error ** 2)))


def budget_model(model, name, fraction):
    # Copy the fitted ensemble before changing its prediction limit.
    if name in ("DecisionTree", "Ridge", "PCA+Ridge"):
        return None
    pipeline = name.startswith("PCA+")
    inner = model.steps[-1][1] if pipeline else model
    predictor = copy.copy(inner)
    if name.endswith("LightGBM"):
        n = inner.booster_.num_trees()
        keyword = "num_iteration"
    elif name == "XGBoost":
        n = inner.get_booster().num_boosted_rounds()
        keyword = "iteration_range"
    elif name == "CatBoost":
        n = inner.tree_count_
        keyword = "ntree_end"
    else:
        hist = name == "HistGradientBoosting"
        trees = inner._predictors if hist else inner.estimators_
        n = len(trees)
    k = max(1, round(n * fraction))
    if name.endswith("LightGBM") or name in ("XGBoost", "CatBoost"):
        kwargs = {keyword: (0, k) if name == "XGBoost" else k}
        return k, lambda X: inner.predict(model[:-1].transform(X) if pipeline else X, **kwargs)
    if hist:
        predictor._predictors = trees[:k]
    else:
        predictor.estimators_ = trees[:k]
        if name == "AdaBoost":
            predictor.estimator_weights_ = inner.estimator_weights_[:k]
    return k, predictor.predict


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quick", action="store_true", help="sample 3000 rows per split")
    ap.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    ap.add_argument("--features", type=Path, default=PREP / "data/features.parquet")
    ap.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1))
    args = ap.parse_args()
    if args.jobs < 1:
        ap.error("--jobs must be positive")
    out = HERE / ("quick-results" if args.quick else "results")
    out.mkdir(exist_ok=True)
    features = settings(P3 / "boosting/results/LightGBM/metadata.json")["features"]
    def load(split):
        df = pd.read_parquet(args.features, columns=features + ["y"], filters=[("split", "==", split)])
        if args.quick:
            df = df.sample(min(len(df), 3000), random_state=42)
        return df[features].to_numpy(dtype="float32"), df.y.to_numpy(dtype="float32")
    X, y = load("train")
    V, v = load("val")
    T, t = load("test")
    rows, trials, budgets = [], [], []
    for name in args.models:
        print(f"Benchmarking {name}", flush=True)
        # Nested, reproducible training samples. AdaBoost uses a 300k cap.
        idx = np.random.default_rng(42).permutation(len(y))
        if name == "AdaBoost":
            idx = idx[:300000]
        A, b = X[idx], y[idx]
        rss = psutil.Process()
        done = threading.Event()
        initial = peak = rss.memory_info().rss
        def monitor():
            nonlocal peak
            while not done.wait(.02):
                peak = max(peak, rss.memory_info().rss)
        with threadpool_limits(args.jobs):
            sampler = threading.Thread(target=monitor)
            sampler.start()
            try:
                model, seconds = fit(name, args.jobs, A, b)
                peak = max(peak, rss.memory_info().rss)
            finally:
                done.set()
                sampler.join()
            pred, latency = timed_prediction(model, V)
            with tempfile.TemporaryDirectory() as tmp:
                file = Path(tmp) / "model.joblib"
                joblib.dump(model, file, compress=3)
                size = file.stat().st_size / 1e6
            single = []
            for row in V[:100]:
                start = time.perf_counter()
                model.predict(row.reshape(1, -1))
                single.append(1000 * (time.perf_counter() - start))
            row = dict(model=name, train_rows=len(b), train_s=seconds, size_MB=size,
                       peak_extra_MB=(peak-initial)/1e6, batch_us_per_row=latency,
                       single_ms_p50=np.median(single), single_ms_p95=np.percentile(single,95),
                       **metrics(v,pred))
            row["test_MAE_train_only"] = metrics(t,np.maximum(model.predict(T),0))["mae"]
            rows.append(row)
            for fraction in (.1,.25,.5,1):
                limited = budget_model(model,name,fraction)
                if limited:
                    k, predict = limited
                    sample = V[:min(50000,len(v))]
                    start = time.perf_counter()
                    prediction = np.maximum(predict(sample),0)
                    elapsed = time.perf_counter()-start
                    if fraction == 1:
                        np.testing.assert_allclose(prediction,pred[:len(sample)],atol=1e-4,rtol=1e-5)
                    budgets.append(dict(model=name, trees=k, fraction=fraction, us_per_row=elapsed*1e6/len(sample),
                                        **metrics(v[:len(sample)],prediction)))
            for count, jobs in sorted({(max(1,len(b)//4),args.jobs),(max(1,len(b)//2),args.jobs),
                                       (len(b),1),(len(b),args.jobs)}):
                with threadpool_limits(jobs):
                    other, elapsed = (model,seconds) if (count,jobs)==(len(b),args.jobs) else fit(name,jobs,A[:count],b[:count])
                    forecast, us = timed_prediction(other,V[:50000])
                    trials.append(dict(model=name,rows=count,threads=jobs,train_s=elapsed,
                                       batch_us_per_row=us,**metrics(v[:50000],forecast)))
        del model, other, A, b
    table = pd.DataFrame(rows)
    table.to_csv(out/"core.csv", index=False)
    pd.DataFrame(trials).to_csv(out/"scaling.csv", index=False)
    pd.DataFrame(budgets,columns=["model","trees","fraction","us_per_row","mae","rmse"]).to_csv(out/"tree_budget.csv",index=False)
    ax = table.plot.scatter(x="train_s",y="mae",logx=True,figsize=(9,5))
    for r in rows:
        ax.annotate(r["model"],(r["train_s"],r["mae"]),fontsize=8)
    ax.set(xlabel="CPU training wall time (seconds)",ylabel="Validation MAE (µg/m³)")
    plt.tight_layout()
    plt.savefig(out/"accuracy_vs_cost.png")
    baseline = metrics(v,V[:,features.index("pm25_lag0")])["mae"]
    (out/"summary.md").write_text(f"# Model efficiency\n\nMachine: {platform.platform()} · {args.jobs} threads · quick={args.quick}\n\nValidation persistence MAE: {baseline:.2f}\n\n"+"```text\n"+table.sort_values("mae").round(3).to_string(index=False)+"\n```"+"\n")
    print("Completed:",out)

if __name__ == "__main__":
    main()
