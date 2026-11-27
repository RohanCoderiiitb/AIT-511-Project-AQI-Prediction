# Phase 3: Boosting models (PyTorch-based pipeline)

Task (same as phase 2): forecast **PM2.5 24 hours ahead**, hourly, per station, as regression.
Data: `../../phase 2 - preprocessing/data/features.parquet` (train 2015–18, val 2019, test 2020 H1).

## Files
Every model script is **self-contained**: data loading, metrics, tuning, timing and saving are inside the file.

| File | What it does |
|---|---|
| `01_adaboost.py` | AdaBoost.R2 with decision trees (scikit-learn, CPU) |
| `02_hist_gradient_boosting.py` | scikit-learn gradient boosting, histogram version (CPU) |
| `03_xgboost.py` | XGBoost (NVIDIA GPU if available) |
| `04_lightgbm.py` | LightGBM (CPU) |
| `05_catboost.py` | CatBoost (NVIDIA GPU if available) |
| `compare.py` | One table of all models vs the persistence and climatology baselines |
| `plots.py` | All charts from the saved results (tuning, learning curves, comparison, efficiency, error breakdowns, feature importance). Nothing is retrained. |

Each model file has three parts:
1. **Shared settings** (paths, split, warning threshold, tuning sizes, refit, log-target). Keep these identical in all five files, or the benchmark is not fair. Only exception: AdaBoost tunes on 100k rows instead of 200k because it is slow.
2. **Shared helpers** (PyTorch data tensors, device choice, metrics, random search, saving). The same code in every file.
3. **Model-specific part**: the search space, how the model is built and fitted, and `main()` with the 6 stages **load → tune → train → validate → test → report**.

### What PyTorch does here
The models are the real libraries. PyTorch does everything around them: it holds X and y as tensors,
joins train + val for the refit, computes every metric (MAE, RMSE, R², top-10% MAE, warning
precision/recall/F1, PR-AUC), draws the random tuning settings, and picks the device
(CUDA GPU > Apple MPS > CPU). Tensors are passed to the libraries with `.numpy()`.
XGBoost and CatBoost train on CUDA when torch sees it; none of the libraries can use Apple MPS.

## Setup and run
```bash
pip install -r requirements.txt          # macOS: brew install libomp  (needed by XGBoost/LightGBM)
cd phase_3_-model_benchmarking/boosting   # from the repo root
python 04_lightgbm.py --trials 3 --no-curves   # quick check first
python 04_lightgbm.py                    # full run (20 random trials + validation curves; AdaBoost: 10 trials)
python compare.py
python plots.py                          # charts -> results/plots/ and results/<Model>/plots/
```
Run everything (stops at the first failure):
```bash
python 04_lightgbm.py && python 03_xgboost.py && python 02_hist_gradient_boosting.py && \
python 05_catboost.py && python 01_adaboost.py && python compare.py && python plots.py
```
Rough order from fastest to slowest: LightGBM, XGBoost, HistGradientBoosting, CatBoost, AdaBoost.

## Protocol
Model selection uses **validation MSE** everywhere: it is the loss all these models minimise
(squared error), and it weights the large misses on polluted days, which matter most for warnings.
1. **Tune** on a 200k-row sample of train (spread evenly over stations and months), scored on a 150k-row sample of val (2019). Test is never used.
   - *Stage A, random search*: `--trials` random settings, all settings changing at once.
   - *Stage B, validation curves*: starting from the stage-A winner, each setting in `SWEEP_GRID` is swept on its own (others fixed), recording train and val MSE. If a value lowers val MSE the setting moves there before the next sweep (one pass of coordinate descent). `--no-curves` skips this stage.
   - Every setting is scored with the tree count the rule below would give it.
2. **Train** the best setting on all of train. Number of trees: grow until val MSE stops improving (early stopping, patience 100; HistGB and AdaBoost grow a fixed maximum and read the curve with staged predictions), then take the **fewest trees whose val MSE is within `TREE_TOLERANCE` = 0.5% of the lowest** (about 0.25% in RMSE). The curve is flat long before its exact minimum, and the extra trees add training time, prediction time and model size for no real gain. The model is then retrained with exactly that many trees.
3. **Validate** on the full 2019 year (optimistic, since 2019 also chose the settings and tree count; test is the honest number).
4. **Test**: retrain on train + val with the same settings and the same tree count (the standard choice), then score 2020 H1 **once**. Only this final model is saved. Never tune on test.
5. Metrics: MAE, RMSE, R², MAE on the top 10% hours, skill vs persistence, and for the "Poor or worse" warning (> 90 µg/m³) precision, recall, F1 and PR-AUC. Plus training time, prediction time, model size and device.

AdaBoost trains on a 300k-row stratified sample of train by default (`FINAL_TRAIN_ROWS`); state this in the report.

## Outputs: `results/<Model>/`
| File | Use it for |
|---|---|
| `model_final.joblib` | The final model, retrained on 2015–19 with the tuned settings and tree count. Use it on 2020 (test) and in the UI. |
| `metadata.json` | Feature list in the right order, log-target flag, best settings, tree count, library versions |
| `best_params.json`, `tuning_trials.csv` | Winning settings and every random-search trial (val MSE, val MAE, train MSE, tree count) |
| `validation_curves.csv` | Stage B: train / val MSE for every value of every setting, `chosen` marks the pick |
| `metrics.csv` | Train / val / test scores, timings, model size (val scores come from the 2015–18 model, computed before the refit) |
| `feature_importance.csv` | Built-in importance of the final model (not for HistGB) |
| `learning_curve.csv` | Val MSE and MAE vs number of trees of the 2015–18 model; `chosen` = tree count used, `lowest` = exact minimum |
| `predictions_val.parquet`, `predictions_test.parquet` | Forecast next to truth and persistence, for error analysis, plots and the UI |

All models are also collected in `results/benchmark.csv`.

### Reusing the saved model (experiments, UI)
The file names start with a number, so load the script with `importlib` to reuse its helpers
(nothing is retrained; `main()` only runs when the file is executed directly):
```python
import importlib
xgbm = importlib.import_module("03_xgboost")
parts, feats = xgbm.load_data()
model, meta = xgbm.load_model("XGBoost")
pred = xgbm.predict_saved(model, meta, parts["test"])     # PM2.5 tensor, µg/m³
print(xgbm.regression_metrics(parts["test"]["y"].values, pred, parts["test"]["pm25_lag0"].values))
```
The final model has seen 2019, so run experiments on 2020 (test), never on 2019.
If an experiment needs 2019, retrain on 2015–18 with `best_params.json` and the tree count in
`metadata.json` (same seed, same model). For experiments that change the training data
(fewer years, removed feature groups), retrain the same way; don't re-tune.
Load models with the same library versions they were saved with (listed in `metadata.json`).
