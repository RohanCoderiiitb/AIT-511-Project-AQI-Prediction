"""LightGBM: forecast PM2.5 24 hours ahead.

Same 6 stages as 03_xgboost.py: load, tune, train, validate, test, report.
Main difference from XGBoost: trees grow leaf-by-leaf (always split the leaf that helps most),
so the size of a tree is controlled by num_leaves rather than max_depth. Usually the fastest.
Runs on CPU (the pip version of LightGBM has no GPU support).

Run:   python 04_lightgbm.py   [--trials 20]
"""
import argparse
import warnings

import lightgbm as lgb

import common as C

NAME = "LightGBM"
MAX_ROUNDS = 5000
EARLY_STOP = 100
warnings.filterwarnings("ignore", message=".*eval_set.*deprecated")   # LightGBM >= 4.7 naming change

SEARCH_SPACE = {
    "learning_rate":     ("log", 0.02, 0.2),
    "num_leaves":        ("logint", 31, 511),   # leaves per tree: the main size control
    "max_depth":         [-1, 8, 12],           # -1 = no depth limit
    "min_child_samples": ("logint", 20, 500),   # smallest allowed leaf (rows)
    "subsample":         ("float", 0.6, 1.0),   # share of rows per tree
    "colsample_bytree":  ("float", 0.5, 1.0),   # share of features per tree
    "reg_lambda":        ("log", 0.1, 20),      # L2 penalty
}


def make_model(params, n_rounds=MAX_ROUNDS):
    return lgb.LGBMRegressor(
        n_estimators=n_rounds, objective="regression", metric="l1",   # l1 = MAE for early stopping
        subsample_freq=1, importance_type="gain", n_jobs=-1, random_state=C.SEED, verbose=-1,
        **params)


def fit(model, X, y, X_val=None, y_val=None):
    Xn, yn = C.to_lib(X), C.to_lib(C.encode_target(y))
    if X_val is None:
        model.fit(Xn, yn)
    else:
        model.fit(Xn, yn, eval_set=[(C.to_lib(X_val), C.to_lib(C.encode_target(y_val)))],
                  callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False)])
    return model


def n_trees_of(model):
    return model.best_iteration_ or model.n_estimators


def predict(model, X):
    return C.decode_prediction(model.predict(C.to_lib(X)))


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
        m = fit(make_model(params), X_ts, y_ts, X_vs, y_vs)
        return C.mae(y_vs, predict(m, X_vs)), {"trees": n_trees_of(m)}

    best_params, _, log = C.random_search(NAME, SEARCH_SPACE, n_trials, trial)

    # 3. TRAIN on all of train
    with C.Timer() as t_train:
        model = fit(make_model(best_params), X_tr, y_tr, X_va, y_va)
    n_trees = n_trees_of(model)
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

    # 6. REPORT
    size_mb = C.save_model(final, NAME)
    eff = {"n_trees": n_trees, "device": "cpu", "train_seconds": t_train.seconds,
           "refit_seconds": refit_s, "predict_ms_per_1k_rows": t_pred.seconds / len(y_va) * 1e6,
           "model_size_MB": size_mb}
    rows = [C.evaluate(NAME, "train", train, p_tr, eff),
            C.evaluate(NAME, "val", val, p_va, eff),
            C.evaluate(NAME, "test", test, p_te, eff)]
    C.save_outputs(NAME, best_params, log, rows,
                   {"val": C.prediction_frame(val, p_va), "test": C.prediction_frame(test, p_te)},
                   feats, final.feature_importances_)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=20)
    main(ap.parse_args().trials)
