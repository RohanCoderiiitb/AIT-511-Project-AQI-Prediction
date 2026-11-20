"""XGBoost: forecast PM2.5 24 hours ahead.

Stages
  1. Load      train (2015-18) / val (2019) / test (2020 H1) as torch tensors
  2. Tune      random search on a sample of train, scored on a sample of val
  3. Train     best settings on ALL of train; early stopping on val picks the number of trees
  4. Validate  score on the full 2019 validation year
  5. Test      (optionally) retrain on train + val, then score 2020 H1 exactly once
  6. Report    metrics, timings, model size, feature importance, predictions

Trains on an NVIDIA GPU automatically if PyTorch can see one (device="cuda"), otherwise CPU.

Run:   python 03_xgboost.py              (20 tuning trials)
       python 03_xgboost.py --trials 3   (quick try)
"""
import argparse

import xgboost as xgb

import common as C

NAME = "XGBoost"
MAX_ROUNDS = 5000      # upper limit on trees; early stopping chooses the real number
EARLY_STOP = 100       # stop when val MAE has not improved for this many trees

SEARCH_SPACE = {
    "learning_rate":    ("log", 0.02, 0.2),    # how big a step each new tree takes
    "max_depth":        ("int", 4, 10),        # how many questions each tree may ask in a row
    "min_child_weight": ("log", 1, 100),       # smallest allowed leaf (bigger = simpler trees)
    "subsample":        ("float", 0.6, 1.0),   # share of rows each tree sees
    "colsample_bytree": ("float", 0.5, 1.0),   # share of features each tree sees
    "reg_lambda":       ("log", 0.1, 20),      # L2 penalty on leaf values
    "gamma":            ("float", 0.0, 5.0),   # minimum improvement needed to make a split
}


def make_model(params, n_rounds=MAX_ROUNDS, early_stop=True):
    return xgb.XGBRegressor(
        n_estimators=n_rounds, tree_method="hist", device="cuda" if C.HAS_CUDA else "cpu",
        objective="reg:squarederror", eval_metric="mae",
        early_stopping_rounds=EARLY_STOP if early_stop else None,
        n_jobs=-1, random_state=C.SEED, **params)


def fit(model, X, y, X_val=None, y_val=None):
    Xn, yn = C.to_lib(X), C.to_lib(C.encode_target(y))
    if X_val is None:
        model.fit(Xn, yn, verbose=False)
    else:
        model.fit(Xn, yn, eval_set=[(C.to_lib(X_val), C.to_lib(C.encode_target(y_val)))], verbose=False)
    return model


def predict(model, X):
    return C.decode_prediction(model.predict(C.to_lib(X)))   # best tree count after early stopping


def main(n_trials):
    # 1. LOAD ------------------------------------------------------------------
    parts, feats = C.load_data()
    train, val, test = parts["train"], parts["val"], parts["test"]
    X_tr, y_tr = C.xy(train, feats)
    X_va, y_va = C.xy(val, feats)
    X_te, _ = C.xy(test, feats)

    # 2. TUNE ------------------------------------------------------------------
    X_ts, y_ts = C.xy(C.stratified_sample(train, C.TUNE_TRAIN_ROWS), feats)
    X_vs, y_vs = C.xy(C.stratified_sample(val, C.TUNE_VAL_ROWS), feats)

    def trial(params):
        m = fit(make_model(params), X_ts, y_ts, X_vs, y_vs)
        return C.mae(y_vs, predict(m, X_vs)), {"trees": m.best_iteration + 1}

    best_params, _, log = C.random_search(NAME, SEARCH_SPACE, n_trials, trial)

    # 3. TRAIN on all of train ---------------------------------------------------
    with C.Timer() as t_train:
        model = fit(make_model(best_params), X_tr, y_tr, X_va, y_va)
    n_trees = model.best_iteration + 1
    print(f"\n[{NAME}] trained on {len(y_tr):,} rows in {t_train.seconds:.0f}s, {n_trees} trees")

    # 4. VALIDATE ---------------------------------------------------------------
    p_tr = predict(model, X_tr)
    with C.Timer() as t_pred:
        p_va = predict(model, X_va)

    # 5. TEST -------------------------------------------------------------------
    final, refit_s = model, 0.0
    if C.REFIT_ON_TRAIN_VAL:
        X_all, y_all = C.join(X_tr, X_va), C.join(y_tr, y_va)
        with C.Timer() as t_refit:
            final = fit(make_model(best_params, n_trees, early_stop=False), X_all, y_all)
        refit_s = t_refit.seconds
        del X_all, y_all
    p_te = predict(final, X_te)

    # 6. REPORT -----------------------------------------------------------------
    size_mb = C.save_model(final, NAME)
    eff = {"n_trees": n_trees, "device": "cuda" if C.HAS_CUDA else "cpu",
           "train_seconds": t_train.seconds, "refit_seconds": refit_s,
           "predict_ms_per_1k_rows": t_pred.seconds / len(y_va) * 1e6, "model_size_MB": size_mb}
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
