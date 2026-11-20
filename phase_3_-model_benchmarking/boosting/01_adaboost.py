"""AdaBoost (AdaBoost.R2 with decision trees): forecast PM2.5 24 hours ahead.

Same 6 stages as 03_xgboost.py: load, tune, train, validate, test, report.

How AdaBoost differs from gradient boosting:
  gradient boosting  -> each new tree predicts the ERRORS left by the trees so far
  AdaBoost           -> each new tree is trained on a re-weighted copy of the data where badly
                        predicted rows count more; the final answer is a weighted median of trees
AdaBoost has no early stopping and is single-threaded CPU code in scikit-learn, so it is by far
the slowest here. The number of trees is tuned like any other setting, and tuning uses fewer rows.

Run:   python 01_adaboost.py   [--trials 10]
"""
import argparse

from sklearn.ensemble import AdaBoostRegressor
from sklearn.tree import DecisionTreeRegressor

import common as C

NAME = "AdaBoost"
TUNE_TRAIN_ROWS = 100_000    # smaller than the other models: AdaBoost is slow
FINAL_TRAIN_ROWS = 300_000   # AdaBoost is single-threaded: on all 842k rows, 300 trees take hours.
                             # 300k rows spread evenly over stations x months keeps every station
                             # and season. Set None to use everything. SAY WHICH in the report.

SEARCH_SPACE = {
    "n_estimators":     [50, 100, 200, 300],       # number of trees
    "learning_rate":    ("log", 0.01, 1.0),        # shrinks each tree's say in the final vote
    "loss":             ["linear", "square", "exponential"],   # how errors turn into row weights
    "max_depth":        ("int", 4, 8),             # depth of each tree
    "min_samples_leaf": ("logint", 20, 500),
}


def make_model(params):
    p = dict(params)
    tree = DecisionTreeRegressor(max_depth=p.pop("max_depth"),
                                 min_samples_leaf=p.pop("min_samples_leaf"), random_state=C.SEED)
    return AdaBoostRegressor(estimator=tree, random_state=C.SEED, **p)


def fit(model, X, y):
    return model.fit(C.to_lib(X), C.to_lib(C.encode_target(y)))


def predict(model, X):
    return C.decode_prediction(model.predict(C.to_lib(X)))


def main(n_trials):
    # 1. LOAD
    parts, feats = C.load_data()
    train, val, test = parts["train"], parts["val"], parts["test"]
    train_fit = C.stratified_sample(train, FINAL_TRAIN_ROWS)
    X_tr, y_tr = C.xy(train_fit, feats)
    X_va, y_va = C.xy(val, feats)
    X_te, _ = C.xy(test, feats)

    # 2. TUNE
    X_ts, y_ts = C.xy(C.stratified_sample(train, TUNE_TRAIN_ROWS), feats)
    X_vs, y_vs = C.xy(C.stratified_sample(val, C.TUNE_VAL_ROWS), feats)

    def trial(params):
        m = fit(make_model(params), X_ts, y_ts)
        return C.mae(y_vs, predict(m, X_vs)), {"trees": len(m.estimators_)}

    best_params, _, log = C.random_search(NAME, SEARCH_SPACE, n_trials, trial)

    # 3. TRAIN on all of train (or FINAL_TRAIN_ROWS of it)
    with C.Timer() as t_train:
        model = fit(make_model(best_params), X_tr, y_tr)
    n_trees = len(model.estimators_)
    print(f"\n[{NAME}] trained on {len(y_tr):,} rows in {t_train.seconds:.0f}s, {n_trees} trees")

    # 4. VALIDATE
    p_tr = predict(model, X_tr)
    with C.Timer() as t_pred:
        p_va = predict(model, X_va)

    # 5. TEST
    final, refit_s = model, 0.0
    if C.REFIT_ON_TRAIN_VAL:
        # use the same share of val rows as of train rows, so the refit stays affordable
        share = len(train_fit) / len(train)
        X_vf, y_vf = C.xy(C.stratified_sample(val, None if share >= 1 else int(share * len(val))), feats)
        X_all, y_all = C.join(X_tr, X_vf), C.join(y_tr, y_vf)
        with C.Timer() as t_refit:
            final = fit(make_model(best_params), X_all, y_all)
        refit_s = t_refit.seconds
        del X_all, y_all
    p_te = predict(final, X_te)

    # 6. REPORT
    size_mb = C.save_model(final, NAME)
    eff = {"n_trees": n_trees, "device": "cpu", "train_rows_used": len(y_tr),
           "train_seconds": t_train.seconds, "refit_seconds": refit_s,
           "predict_ms_per_1k_rows": t_pred.seconds / len(y_va) * 1e6, "model_size_MB": size_mb}
    rows = [C.evaluate(NAME, "train", train_fit, p_tr, eff),
            C.evaluate(NAME, "val", val, p_va, eff),
            C.evaluate(NAME, "test", test, p_te, eff)]
    C.save_outputs(NAME, best_params, log, rows,
                   {"val": C.prediction_frame(val, p_va), "test": C.prediction_frame(test, p_te)},
                   feats, final.feature_importances_)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=10)
    main(ap.parse_args().trials)
