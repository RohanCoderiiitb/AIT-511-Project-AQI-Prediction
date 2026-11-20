# Phase 3: Boosting models (PyTorch-based pipeline)

Task (same as phase 2): forecast **PM2.5 24 hours ahead**, hourly, per station, as regression.
Data: `../phase 2 - preprocessing/data/features.parquet` (train 2015–18, val 2019, test 2020 H1).

## Files
| File | What it does |
|---|---|
| `common.py` | Shared PyTorch code: data as tensors, device choice, all metrics, random search, timing, saving. **Every model uses it**, so results are comparable. |
| `01_adaboost.py` | AdaBoost.R2 with decision trees (scikit-learn, CPU) |
| `02_hist_gradient_boosting.py` | scikit-learn gradient boosting, histogram version (CPU) |
| `03_xgboost.py` | XGBoost (NVIDIA GPU if available) |
| `04_lightgbm.py` | LightGBM (CPU) |
| `05_catboost.py` | CatBoost (NVIDIA GPU if available) |
| `compare.py` | One table of all models vs the persistence and climatology baselines |

Each model script runs the same 6 stages: **load → tune → train → validate → test → report**.

### What PyTorch does here
The models are the real libraries. PyTorch does everything around them: it holds X and y as tensors,
joins train + val for the refit, computes every metric (MAE, RMSE, R², top-10% MAE, warning
precision/recall/F1, PR-AUC), draws the random tuning settings, and picks the device
(CUDA GPU > Apple MPS > CPU). Tensors are passed to the libraries with `.numpy()`.
XGBoost and CatBoost train on CUDA when torch sees it; none of the libraries can use Apple MPS.

## Setup and run
```bash
pip install -r requirements.txt          # macOS: brew install libomp  (needed by XGBoost/LightGBM)
cd "phase 3 - boosting"
python 04_lightgbm.py --trials 3         # quick check first
python 04_lightgbm.py                    # full run (20 trials)
python compare.py
```
Rough order from fastest to slowest: LightGBM, XGBoost, HistGradientBoosting, CatBoost, AdaBoost.

## Protocol (must be the same for every model, including DT / RF / PCA)
1. **Tune** with random search: fit on a 200k-row sample of train (spread evenly over stations and months), score MAE on a 150k-row sample of val.
2. **Train** the best setting on all of train. For boosting, the number of trees is chosen by early stopping on val (MAE).
3. **Validate** on the full 2019 year.
4. **Test**: retrain on train + val with the same settings and tree count, then score 2020 H1 **once**. Never tune on test.
5. Metrics: MAE, RMSE, R², MAE on the top 10% hours, skill vs persistence, and for the "Poor or worse" warning (> 90 µg/m³) precision, recall, F1 and PR-AUC. Plus training time, prediction time, model size and device.

AdaBoost trains on a 300k-row stratified sample of train by default (`FINAL_TRAIN_ROWS`), because it is single-threaded; state this in the report.
Settings shared by all models are at the top of `common.py` (`TUNE_TRAIN_ROWS`, `REFIT_ON_TRAIN_VAL`, `USE_LOG_TARGET`).

## Outputs: `results/<Model>/`
`best_params.json`, `tuning_trials.csv`, `metrics.csv`, `feature_importance.csv`,
`predictions_val.parquet`, `predictions_test.parquet` (for error analysis and the UI), `model.joblib`.
All models are also collected in `results/benchmark.csv`.
