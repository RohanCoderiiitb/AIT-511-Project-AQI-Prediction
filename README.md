# AIT-511-Project-AQI-Prediction

## Fixes to make before running experiments

The five boosting models (`phase_3_-model_benchmarking/boosting/`) are done. They pick hyperparameters and the number of trees by **validation MSE** (2019), and the tree count is the fewest trees whose val MSE is within 0.5% of the lowest. The models below must follow the same rules before Phase 4 experiments are run, or the models in the final comparison will have been chosen in different ways.

**Why MSE:** every model here is trained to minimise squared error, so it is judged by the same loss. PM2.5 is strongly skewed (2019: mean 78, median 51), and MSE gives more weight to the polluted hours that drive the > 90 µg/m³ warning. Keep reporting MAE, RMSE etc. as before.

### 1. Decision Tree: `phase_3_-model_benchmarking/decision_tree/decision_tree.py`
- **Tune on val MSE, not MAE.** In `score_tree()`, compute train and val MSE (keep MAE too). In `select_best()`, sort by `val_MSE`. In `plot_tuning()`, plot MSE.
- **Refit on train + val before test.** Every other model refits on 2015–19 before scoring 2020 H1. The tree currently scores test with the 2015–18 fit. Keep the 2015–18 fit for the val score, refit the chosen settings on train + val for test, and save that tree as `decision_tree.joblib`.
- **Save the chosen settings** to `decision_tree/best_params.json` (`max_depth`, `min_samples_leaf`) so the PCA script can read them.
- **Fix the README.** It says depth 16, but the saved tree has depth 13. Point it at `tuning.csv` and `comparison.csv` instead of hard-coding numbers.

### 2. Random Forest: `phase_3_-model_benchmarking/trees_and_pca/07_random_forest.py`
- **Tune on val MSE.** The random search scores trials by val MAE: make `trial()` return val MSE.
- **Tree count by val MSE.** `grow_and_pick()` keeps the fewest trees within 0.25% of the best val MAE. Change it to the fewest trees within 0.5% of the lowest val MSE, the boosting rule.
- Easiest route: copy the shared settings/helpers block from `boosting/04_lightgbm.py` (it has `mse`, `pick_n_trees`, `validation_curves`, `save_learning_curve`). Optionally add per-hyperparameter validation curves like the boosting scripts.

### 3. PCA benchmark: `phase_3_-model_benchmarking/pca/run_pca_analysis.py`
- **Rerun it after steps 1 and 2.** It reuses the tuned settings of XGBoost, AdaBoost, Random Forest and Decision Tree, and reads them when it runs.
- **Read the Decision Tree settings from the file.** They are hard-coded (`max_depth=13, min_samples_leaf=1000`). Load them from `decision_tree/best_params.json`.
- **Tune Ridge's `alpha`.** It is fixed at `alpha=100` and was never tuned. Sweep `alpha` (e.g. 0.01 to 100,000 on a log scale), fitted on train, and pick the lowest val MSE for each feature set (raw, PCA-90%, PCA-95%).
- **Remove the silent fallbacks.** If a metadata file is missing, the script quietly uses old hard-coded settings (e.g. `.get("n_trees", 199)`). Make it stop with an error instead.
- **Match AdaBoost's refit size.** For the train + val refit it samples 300k rows. `01_adaboost.py` uses the same *share* of rows (300k of train, so about 540k of train + val). Scale the sample the same way.
- **Install `seaborn`** in the venv first (`venv/bin/pip install seaborn`). The script imports it, and it is missing.

### 4. Then, in this order
1. `python phase_3_-model_benchmarking/decision_tree/decision_tree.py`
2. `python phase_3_-model_benchmarking/trees_and_pca/07_random_forest.py`
3. `python phase_3_-model_benchmarking/pca/run_pca_analysis.py`
4. `python dashboard/refresh.py`
5. Phase 4 experiments

## Air Atlas dashboard

Open `dashboard/index.html` in a browser. The dashboard runs offline. The overview uses archived city-level monthly means, and the model comparison reads exported validation and test scores. The forecast lab runs the saved LightGBM trees in the browser. Try the illustrative scenario, paste one complete numeric feature row from Phase 2, or select the persistence baseline. Forecasts are PM2.5 concentrations at t + 24 hours. The project warning threshold is greater than 90 µg/m³.

After changing project results or retraining LightGBM, run `python3 dashboard/refresh.py` from the repository root to refresh the bundled data and model.
