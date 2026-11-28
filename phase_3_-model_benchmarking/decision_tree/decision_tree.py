"""Train the 24-hour PM2.5 regression tree. Run with python decision_tree.py."""

from importlib import import_module
import json
from pathlib import Path
import sys

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.tree import DecisionTreeRegressor

HERE = Path(__file__).resolve().parent
PREP = HERE.parents[1] / "phase 2 - preprocessing"
sys.path.insert(0, str(PREP))
metrics = import_module("05_baselines").metrics  # Use the project's original scoring rules.
COARSE_DEPTHS = [4, 8, 12, 16, 20, 24, 32]
# Cover small leaves, the region around 500, and much stronger smoothing.
LEAF_SIZES = [1, 10, 50, 150, 300, 500, 1000, 2500, 10000]


def load_split(name, features):
    # Select only the documented inputs and the measured future target.
    data = pd.read_parquet(PREP / "data/features.parquet", columns=features + ["y"],
                           filters=[("split", "==", name)])
    return data[features], data["y"].to_numpy(dtype="float64")


def tree(depth, leaf):
    return DecisionTreeRegressor(criterion="squared_error", max_depth=depth,
                                 min_samples_leaf=leaf, random_state=42)


def plot_tuning(scores, best, baseline):
    fig, (ax, gap) = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
    # Compare the best coarse depth for each leaf size with its unrestricted tree.
    unrestricted = scores[scores.max_depth.isna()].sort_values("min_samples_leaf")
    coarse = scores[scores.max_depth.isin(COARSE_DEPTHS) | scores.max_depth.isna()]
    by_leaf = coarse.groupby("min_samples_leaf").val_MSE.min()
    ax.plot(by_leaf.index, by_leaf, "o-", label="Best coarse setting")
    ax.plot(unrestricted.min_samples_leaf, unrestricted.val_MSE, "s--", label="No depth cap")
    ax.axhline(baseline, color="gray", linestyle=":", label="Persistence")
    ax.set(xscale="log", xlabel="Minimum training rows per leaf (log scale)",
           title="2019 validation error by leaf size")
    ax.legend(fontsize=9)

    chosen = scores[scores.min_samples_leaf == best.min_samples_leaf]
    natural_depth = int(chosen.unrestricted_depth.iloc[0])
    curve = chosen.dropna(subset=["max_depth"]).sort_values("max_depth")
    gap.plot(curve.max_depth, curve.train_MSE, ".-", label="Training")
    gap.plot(curve.max_depth, curve.val_MSE, ".-", label="Validation")
    gap.scatter(natural_depth, chosen[chosen.max_depth.isna()].val_MSE, marker="o",
                facecolors="none", edgecolors="black", s=90, label="Uncapped tree")
    best_depth = natural_depth if pd.isna(best.max_depth) else int(best.max_depth)
    gap.scatter(best_depth, best.val_MSE, marker="*", s=130, color="black", label="Selected")
    gap.set(title=f"Depth sweep · minimum leaf size {int(best.min_samples_leaf):,}",
            xlabel="Maximum depth")
    gap.legend(fontsize=9)
    for panel in (ax, gap):
        panel.set_ylabel("Mean squared error (µg/m³)²")
        panel.grid(axis="y", alpha=.2)
    fig.savefig(HERE / "tuning.png", dpi=180)
    plt.close(fig)


def plot_comparison(comparison):
    errors = comparison.pivot(index="model", columns="split", values="MSE")
    ax = errors[["val", "test"]].plot.barh(color=["#226b83", "#eaa158"], figsize=(8, 4))
    ax.set(xlabel="Mean squared error (µg/m³)²", ylabel="", title="24-hour PM2.5 forecast error")
    ax.set_yticks(range(len(errors)), [name.replace("_", " ").title() for name in errors.index])
    ax.legend(["2019 validation", "2020 test"])
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.1f", padding=2)
    ax.margins(x=.12)
    ax.figure.tight_layout()
    ax.figure.savefig(HERE / "model_comparison.png", dpi=180)
    plt.close(ax.figure)


def score_tree(depth, leaf, X_train, y_train, X_val, y_val):
    model = tree(depth, leaf).fit(X_train, y_train)
    train_pred = model.predict(X_train)
    val_pred = model.predict(X_val)
    train_mse = mean_squared_error(y_train, train_pred)
    val_mse = mean_squared_error(y_val, val_pred)
    print(f"depth={depth}, leaf={leaf}, validation MSE={val_mse:.3f}", flush=True)
    return dict(max_depth=depth, min_samples_leaf=leaf, train_MSE=train_mse,
                val_MSE=val_mse, train_MAE=mean_absolute_error(y_train, train_pred),
                val_MAE=mean_absolute_error(y_val, val_pred), actual_depth=model.get_depth())


def select_best(scores):
    # Exact MSE ties favor the smaller depth cap, then the larger minimum leaf.
    return scores.sort_values(["val_MSE", "max_depth", "min_samples_leaf"],
                              ascending=[True, True, False], na_position="last").iloc[0]


def main():
    features = pd.read_csv(PREP / "tables/feature_list.csv")["feature"].tolist()
    X_train, y_train = load_split("train", features)
    X_val, y_val = load_split("val", features)
    data = (X_train, y_train, X_val, y_val)

    trials = []
    for leaf in LEAF_SIZES:
        # The unrestricted fit tells us how deep this tree can grow on these rows.
        full = score_tree(None, leaf, *data)
        limit = full["actual_depth"]
        trials.append(dict(**full, unrestricted_depth=limit))
        for depth in COARSE_DEPTHS:
            if depth <= limit:
                trials.append(dict(**score_tree(depth, leaf, *data), unrestricted_depth=limit))

    # At the most promising leaf size, fill in every integer depth up to saturation.
    best = select_best(pd.DataFrame(trials))
    leaf, limit = int(best.min_samples_leaf), int(best.unrestricted_depth)
    for depth in range(1, limit + 1):
        if depth not in COARSE_DEPTHS:
            trials.append(dict(**score_tree(depth, leaf, *data), unrestricted_depth=limit))
    # One cap beyond the observed depth checks that the curve has reached its plateau.
    check_depth = next((d for d in COARSE_DEPTHS if d > limit), limit + 1)
    trials.append(dict(**score_tree(check_depth, leaf, *data), unrestricted_depth=limit))
    save_benchmark(pd.DataFrame(trials), *data)


def save_benchmark(scores, X_train, y_train, X_val, y_val):
    scores = scores.sort_values(["min_samples_leaf", "max_depth"])
    columns = ["max_depth", "min_samples_leaf", "unrestricted_depth",
               "train_MSE", "val_MSE", "train_MAE", "val_MAE"]
    scores[columns].to_csv(HERE / "tuning.csv", index=False, na_rep="uncapped")
    best = select_best(scores)
    plot_tuning(scores, best, mean_squared_error(y_val, X_val["pm25_lag0"]))
    depth = None if pd.isna(best.max_depth) else int(best.max_depth)
    leaf = int(best.min_samples_leaf)
    print(f"Selected max_depth={depth}, min_samples_leaf={leaf}, validation MSE={best.val_MSE:.3f}")
    val_tree = tree(depth, leaf).fit(X_train, y_train)
    # The final forecast can use 2019 observations after validation has selected the settings.
    final_tree = tree(depth, leaf).fit(pd.concat([X_train, X_val]), np.concatenate([y_train, y_val]))
    X_test, y_test = load_split("test", X_train.columns.tolist())
    rows = []
    for split, model, X, y in [("val", val_tree, X_val, y_val), ("test", final_tree, X_test, y_test)]:
        rows.append(dict(split=split, model="decision_tree", rows=len(y), **metrics(y, model.predict(X))))

    # Compare against Phase 2 baselines on the same rows and with the same metrics.
    baselines = pd.read_csv(PREP / "tables/baselines.csv").rename(columns={"baseline": "model"})
    comparison = pd.concat([baselines[baselines.split.isin(["val", "test"])], pd.DataFrame(rows)])
    # The shared benchmark already reports RMSE for both models and baselines.
    comparison["MSE"] = comparison["RMSE"] ** 2
    reference = comparison[comparison.model == "persistence"].set_index("split").MAE
    comparison["skill_vs_persistence"] = 1 - comparison.MAE / comparison.split.map(reference)
    comparison.to_csv(HERE / "comparison.csv", index=False)
    plot_comparison(comparison)
    joblib.dump(val_tree, HERE / "decision_tree_val.joblib")
    joblib.dump(final_tree, HERE / "decision_tree.joblib")
    settings = {"max_depth": depth, "min_samples_leaf": leaf}
    (HERE / "best_params.json").write_text(json.dumps(settings, indent=2) + "\n")
    print(comparison[["split", "model", "MSE", "MAE", "RMSE", "R2"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
