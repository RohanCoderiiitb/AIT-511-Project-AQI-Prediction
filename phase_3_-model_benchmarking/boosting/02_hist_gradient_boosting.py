"""Classic gradient boosting (scikit-learn HistGradientBoostingRegressor): PM2.5 24 hours ahead.

This is scikit-learn's own gradient boosting. The older GradientBoostingRegressor is far too slow
for 840k rows, so we use the "Hist" version, which bins each feature into 255 buckets first
(the same trick LightGBM and XGBoost use). CPU only.

Same 6 stages as 03_xgboost.py. One difference: scikit-learn's built-in early stopping can only
hold out a RANDOM slice of train, which would mix time periods. So instead we train up to
MAX_ITER trees, check the val MAE after every tree (staged_predict, scored in torch),
and keep the best count.

Run:   python 02_hist_gradient_boosting.py   [--trials 20]
"""
import argparse

from sklearn.ensemble import HistGradientBoostingRegressor

import common as C

NAME = "HistGradientBoosting"
MAX_ITER = 1000

SEARCH_SPACE = {
    "learning_rate":     ("log", 0.03, 0.3),
    "max_leaf_nodes":    ("logint", 31, 255),   # leaves per tree
    "max_depth":         [None, 8, 12],
    "min_samples_leaf":  ("logint", 20, 500),
    "l2_regularization": ("log", 1e-3, 10),
    "max_features":      ("float", 0.5, 1.0),   # share of features per split (sklearn >= 1.4)
}


def make_model(params, n_iter=MAX_ITER):
    return HistGradientBoostingRegressor(loss="squared_error", max_iter=n_iter, early_stopping=False,
                                         random_state=C.SEED, **params)


def fit(model, X, y):
    return model.fit(C.to_lib(X), C.to_lib(C.encode_target(y)))


def predict(model, X):
    return C.decode_prediction(model.predict(C.to_lib(X)))


def best_tree_count(model, X_val, y_val):
    """Val MAE after every tree; return the tree count with the lowest MAE (our early stopping)."""
    best_mae, best_n = float("inf"), 1
    for n, p in enumerate(model.staged_predict(C.to_lib(X_val)), start=1):
        m = C.mae(y_val, C.decode_prediction(p))
        if m < best_mae:
            best_mae, best_n = m, n
    return best_n, best_mae


def main(n_trials):
    # 1. LOAD
    parts, feats = C.load_data()
    train, val, test = parts["train"], parts["val"], parts["test"]
    X_tr, y_tr = C.xy(train, feats)
    X_va, y_va = C.xy(val, feats)
    X_te, _ = C.xy(test, feats)

    # 2. TUNE
    X_ts, y_ts = C.xy(C.stratified_sample(train, C.TUNE_TRAIN_ROWS), feats)
    X_vs, y_vs = C.xy(C.stratified_sample(val, C.TUNE_VAL_ROWS), feats)

    def trial(params):
        m = fit(make_model(params), X_ts, y_ts)
        n, score = best_tree_count(m, X_vs, y_vs)
        return score, {"trees": n}

    best_params, _, log = C.random_search(NAME, SEARCH_SPACE, n_trials, trial)

    # 3. TRAIN on all of train: first find the best tree count on val, then fit exactly that many
    long_model = fit(make_model(best_params), X_tr, y_tr)
    n_trees, _ = best_tree_count(long_model, X_va, y_va)
    del long_model
    with C.Timer() as t_train:
        model = fit(make_model(best_params, n_trees), X_tr, y_tr)
    print(f"\n[{NAME}] trained on {len(y_tr):,} rows in {t_train.seconds:.0f}s, {n_trees} trees")

    # 4. VALIDATE
    p_tr = predict(model, X_tr)
    with C.Timer() as t_pred:
        p_va = predict(model, X_va)

    # 5. TEST
    final, refit_s = model, 0.0
    if C.REFIT_ON_TRAIN_VAL:
        X_all, y_all = C.join(X_tr, X_va), C.join(y_tr, y_va)
        with C.Timer() as t_refit:
            final = fit(make_model(best_params, n_trees), X_all, y_all)
        refit_s = t_refit.seconds
        del X_all, y_all
    p_te = predict(final, X_te)

    # 6. REPORT  (this model has no built-in feature importance; use SHAP/permutation later)
    size_mb = C.save_model(final, NAME)
    eff = {"n_trees": n_trees, "device": "cpu", "train_seconds": t_train.seconds,
           "refit_seconds": refit_s, "predict_ms_per_1k_rows": t_pred.seconds / len(y_va) * 1e6,
           "model_size_MB": size_mb}
    rows = [C.evaluate(NAME, "train", train, p_tr, eff),
            C.evaluate(NAME, "val", val, p_va, eff),
            C.evaluate(NAME, "test", test, p_te, eff)]
    C.save_outputs(NAME, best_params, log, rows,
                   {"val": C.prediction_frame(val, p_va), "test": C.prediction_frame(test, p_te)})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=20)
    main(ap.parse_args().trials)
