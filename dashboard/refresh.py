"""Rebuild the offline dashboard from the project's saved research outputs."""
import csv
import json
import pickletools
import re
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
EDA = ROOT / "phase 1 - eda" / "tables"
MODELS = ROOT / "phase_3_-model_benchmarking"
BOOST = MODELS / "boosting" / "results"


def rows(path):
    with path.open(newline="") as source:
        return list(csv.DictReader(source))


def save(name, variable, data):
    (HERE / name).write_text(f"const {variable} = " + json.dumps(data, separators=(",", ":")) + ";\n")


def main():
    scores = rows(BOOST / "comparison.csv")
    scores.extend(r for r in rows(MODELS / "decision_tree/comparison.csv") if r["model"] == "decision_tree")
    scores.extend(r for r in rows(MODELS / "trees_and_pca/results/RandomForest/metrics.csv") if r["split"] != "train")
    pca = {s: rows(MODELS / f"pca/tables/model_benchmarking_{s}.csv") for s in ("val", "test")}
    phase4 = ROOT / "phase_4_-additional_analysis"
    efficiency = phase4 / "C_model_efficiency/results"
    analyses = {name: rows(efficiency / f"{name}.csv") for name in ("core", "scaling", "tree_budget")}
    analyses["forecasts"] = rows(phase4 / "B_data_prediction_visualization/results/metrics.csv")
    analyses["robustness"] = rows(phase4 / "D_robustness_sensitivity/results/tables/D12_scorecard.csv")
    save("data.js", "atlas", dict(monthly=rows(EDA / "monthly_mean_pm25_by_city.csv"),
         cities=rows(EDA / "rows_per_city.csv"), inventory=rows(EDA / "inventory.csv"),
         scores=scores, pca=pca, analyses=analyses))
    # Read the embedded native LightGBM text without executing the pickle.
    meta = json.loads((BOOST / "LightGBM/metadata.json").read_text())
    packed = zlib.decompress((BOOST / "LightGBM/model_final.joblib").read_bytes())
    model = next(arg for _, arg, _ in pickletools.genops(packed)
                 if isinstance(arg, str) and arg.startswith("tree\n"))
    trees = []
    for section in re.split(r"(?m)^Tree=\d+\n", model)[1:]:
        fields = dict(line.split("=", 1) for line in section.split("\n\n")[0].splitlines() if "=" in line)
        if set(fields["decision_type"].split()) != {"2"} or fields["num_cat"] != "0":
            raise ValueError("This export supports numerical splits with default-left routing only.")
        trees.append({k: [cast(v) for v in fields[k].split()] for k, cast in
                      [("split_feature", int), ("threshold", float), ("left_child", int),
                       ("right_child", int), ("leaf_value", float)]})
    assert len(trees) == meta["n_trees"] and "objective=regression\n" in model
    save("model.js", "trained", dict(features=meta["features"], trees=trees,
         logTarget=meta["use_log_target"], threshold=meta["warn_threshold"]))


if __name__ == "__main__":
    main()
