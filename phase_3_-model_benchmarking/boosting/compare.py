"""Put every model that has been run next to the phase 2 baselines, for val and test.

Run after any of the model scripts:   python compare.py
Output: results/comparison.csv (and a printed table)
"""
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent.parent
RESULTS = HERE / "results"

COLS = ["MAE", "RMSE", "R2", "MAE_top10pct", "skill_vs_persistence",
        "warn_precision", "warn_recall", "warn_F1", "PR_AUC",
        "n_trees", "train_seconds", "predict_ms_per_1k_rows", "model_size_MB"]


def main():
    bench = pd.read_csv(RESULTS / "benchmark.csv")
    base = pd.read_csv(PROJECT / "phase 2 - preprocessing" / "tables" / "baselines.csv")
    base = base.rename(columns={"baseline": "model"})
    base["model"] = "baseline: " + base["model"]
    table = pd.concat([base, bench], ignore_index=True)
    table = table[table["split"].isin(["val", "test"])]
    table = table[["split", "model"] + [c for c in COLS if c in table.columns]]
    table = table.sort_values(["split", "MAE"], ascending=[False, True])
    table.to_csv(RESULTS / "comparison.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        for split in ["val", "test"]:
            print(f"\n=== {split} (sorted by MAE, lower is better) ===")
            print(table[table.split == split].drop(columns="split").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
