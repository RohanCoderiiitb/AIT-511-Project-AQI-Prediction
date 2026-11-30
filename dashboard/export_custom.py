"""Export fitted project estimators as compressed, offline browser assets."""
import base64
import gzip
import json
import re
import struct
import sys
import zlib
import tempfile
from pathlib import Path

import joblib
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PHASE3 = ROOT / "phase_3_-model_benchmarking"
ROBUST = ROOT / "phase_4_-additional_analysis/D_robustness_sensitivity"
sys.path.insert(0, str(ROBUST))


def tree(estimator):
    t = estimator.tree_
    return [t.feature.tolist(), t.threshold.tolist(), t.children_left.tolist(),
            t.children_right.tolist(), t.value.ravel().tolist()]


def export(name, m):
    if name == "DecisionTree":
        return dict(trees=[tree(m)])
    if name in ("AdaBoost", "RandomForest"):
        data = dict(trees=[tree(t) for t in m.estimators_])
        if name == "AdaBoost":
            data["weights"] = m.estimator_weights_[:len(m.estimators_)].tolist()
        else:
            data["average"] = True
        return data
    if name == "HistGradientBoosting":
        trees = []
        for (predictor,) in m._predictors:
            n = predictor.nodes
            assert not n["is_categorical"].any()
            trees.append([n["feature_idx"].tolist(), n["num_threshold"].tolist(),
                          np.where(n["is_leaf"], -1, n["left"].astype(int)).tolist(),
                          n["right"].tolist(), n["value"].tolist()])
        return dict(trees=trees, bias=m._baseline_prediction.item())
    if name == "CatBoost":
        with tempfile.TemporaryDirectory() as temp:
            path = str(Path(temp) / "model.json")
            m.save_model(path, format="json")
            spec = json.loads(Path(path).read_text())
        trees = []
        for t in spec["oblivious_trees"]:
            splits = t["splits"] or []
            assert all(s["split_type"] == "FloatFeature" for s in splits)
            trees.append([[s["float_feature_index"], s["border"]] for s in splits] + [t["leaf_values"]])
        return dict(oblivious=trees, scaleBias=spec["scale_and_bias"])
    if name == "XGBoost":
        spec = json.loads(m.get_booster().save_raw(raw_format="json"))["learner"]
        trees = []
        for t in spec["gradient_booster"]["model"]["trees"]:
            assert not any(t["split_type"])
            trees.append([t["split_indices"], t["split_conditions"], t["left_children"],
                          t["right_children"], t["split_conditions"]])
        return dict(trees=trees, strict=True, bias=float(spec["learner_model_param"]["base_score"].strip("[]")))
    # Collapse the fitted scaler, optional PCA and Ridge into one affine map.
    scaler, *rest = m.estimator.steps
    scaler = scaler[1]
    ridge = rest[-1][1]
    coef, bias = ridge.coef_.astype(float), float(ridge.intercept_)
    if len(rest) == 2:
        pca = rest[0][1]
        coef = coef @ pca.components_
        bias -= coef @ pca.mean_
    coef /= scaler.scale_
    return dict(coef=coef.tolist(), bias=bias - coef @ scaler.mean_)


def main():
    paths = {p.parent.name: p for p in PHASE3.glob("*/results/*/model_final.joblib")}
    paths.pop("LightGBM")  # Already exported by refresh.py.
    paths["DecisionTree"] = PHASE3 / "decision_tree/decision_tree.joblib"
    paths.update({name: ROBUST / f"results/models/ref_{name}.joblib" for name in ("Ridge", "PCA_Ridge")})
    folder = HERE / "custom-models"
    folder.mkdir(exist_ok=True)
    for name, path in paths.items():
        model = joblib.load(path)
        data = export(name, model)
        if name == "XGBoost":
            # Older XGBoost readers reset vector base scores to 0.5. Recover the
            # original intercept from the native UBJSON inside the saved estimator.
            native = zlib.decompress(path.read_bytes())
            field = re.search(rb"base_scoreSL(.{8})", native, flags=re.DOTALL)
            if field:
                length = struct.unpack(">Q", field.group(1))[0]
                score = native[field.end():field.end()+length].decode()
                data["bias"] = float(score.strip("[]"))
        meta_path = path.parent / "metadata.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text())
            data.update(features=meta["features"], logTarget=meta["use_log_target"])
        else:
            data["features"] = list(model.features if hasattr(model, "features") else model.feature_names_in_)
        packed = gzip.compress(json.dumps(data, separators=(",", ":"), allow_nan=False).encode(), mtime=0)
        (folder / f"{name}.js").write_text(f'customPayload("{name}","{base64.b64encode(packed).decode()}");\n')


if __name__ == "__main__":
    main()
