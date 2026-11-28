# AIT-511-Project-AQI-Prediction

## Benchmark status and remaining work

The five boosting models (`phase_3_-model_benchmarking/boosting/`) are done. They pick hyperparameters and the number of trees by **validation MSE** (2019), and the tree count is the fewest trees whose val MSE is within 0.5% of the lowest. The decision-tree benchmark and Phase 4B visualization have been run. Random Forest and the PCA benchmark are done too. Every tuned model, Ridge included, is selected on 2019 validation MSE.

**Why MSE:** every model here is trained to minimise squared error, so it is judged by the same loss. PM2.5 is strongly skewed (2019: mean 78, median 51), and MSE gives more weight to the polluted hours that drive the > 90 µg/m³ warning. Keep reporting MAE, RMSE etc. as before.

### 1. Decision tree and Phase 4B (completed)

The decision tree fits with squared error and selects depth and minimum leaf size by the lowest 2019 validation MSE. Each trial records MSE and MAE. Validation uses the 2015–18 fit. The tree refits through 2019 for the 2020 test. The selected tree had a depth cap of **12** and a minimum leaf size of **1,000**. The benchmark and Phase 4B both report its 2020 test MAE as **21.22 µg/m³**. The tree script saves both fits and records the settings in `best_params.json`. [Decision tree benchmark](phase_3_-model_benchmarking/decision_tree/README.md)

To reproduce this result and the Phase 4B figures, run these two scripts from the repository root with the existing Phase 2 features and Phase 3 forecasts. The visualization script uses the matching tree for each split. [Phase 4B results and plots](phase_4_-additional_analysis/B_data_prediction_visualization/README.md)

```bash
python3 phase_3_-model_benchmarking/decision_tree/decision_tree.py && \
python3 phase_4_-additional_analysis/B_data_prediction_visualization/run_B.py
```

### 2. Random Forest (completed): `phase_3_-model_benchmarking/trees_and_pca/07_random_forest.py`
The random search and the tree count now use validation MSE. The tree count is the fewest trees whose val MSE is within 0.5% of the lowest, the boosting rule. The search picked the same settings as before (`max_depth=20`, `min_samples_leaf=29`, `max_features=0.33`, `max_samples≈0.38`). The tree count dropped from 100 to **50**, since 50 trees are within 0.5% of the lowest val MSE. 2019 val MAE **27.97**, 2020 test MAE **20.16 µg/m³**. Validation uses the 2015–18 fit, and the test uses a refit on 2015–19.

### 3. PCA benchmark: `phase_3_-model_benchmarking/pca/run_pca_analysis.py`
- **Rerun after steps 1 and 2 (done).** It reuses the tuned settings of XGBoost, AdaBoost, Random Forest and Decision Tree, and reads them when it runs.
- **Decision Tree settings (done).** Read from `decision_tree/best_params.json` (`max_depth=12, min_samples_leaf=1000`); the script stops if the file is missing.
- **Ridge `alpha` (done).** Swept from 0.01 to 100,000 (log scale), fitted on 2015–18 and picked by lowest 2019 val MSE for each feature set: raw **1,000**, PCA-90% and PCA-95% **31,623**. Saved in `pca/tables/ridge_alpha.json` (sweep in `ridge_alpha_sweep.csv`); Phase 4B reads the same file.
- **Remove the silent fallbacks.** If a metadata file is missing, the script quietly uses old hard-coded settings (e.g. `.get("n_trees", 199)`). Make it stop with an error instead.
- **AdaBoost refit size (done).** Sampled as in `01_adaboost.py`: 300k rows of train for validation, and for the train + val refit the same share of 2019 rows added (about 540k in total).
- **`seaborn` (done).** Installed in the venv.

### 4. Then, in this order
1. `python phase_3_-model_benchmarking/decision_tree/decision_tree.py`
2. `python phase_3_-model_benchmarking/trees_and_pca/07_random_forest.py`
3. `python phase_3_-model_benchmarking/pca/run_pca_analysis.py`
4. `python dashboard/refresh.py`
5. Phase 4 experiments

## Air Atlas dashboard

Open `dashboard/index.html` in a browser. The dashboard runs offline. The overview uses archived city-level monthly means, and the model comparison reads exported validation and test scores. The forecast lab runs the saved LightGBM trees in the browser. Try the illustrative scenario, paste one complete numeric feature row from Phase 2, or select the persistence baseline. Forecasts are PM2.5 concentrations at t + 24 hours. The project warning threshold is greater than 90 µg/m³.

After changing project results or retraining LightGBM, run `python3 dashboard/refresh.py` from the repository root to refresh the bundled data and model.

## Part C model efficiency

[Run the CPU benchmarks](phase_4_-additional_analysis/C_model_efficiency/README.md) to compare training cost, memory, prediction latency and held-out accuracy using the current Phase 3 model settings.
