# Phase 4B · Data and prediction visualization

We predict hourly PM2.5 at each station **24 hours ahead**. A warning means the target hour exceeds 90 µg/m³. The project applies this threshold hourly. Official PM2.5 categories use 24-hour averages.

## Findings

- Training-period PM2.5 averaged **141 µg/m³ in winter** and **44 in the monsoon**. Before warning hours, the preceding day’s average PM2.5 had a median of **145 µg/m³**, compared with **47** before other hours. [Data patterns](results/data_patterns.png)
- On **391,681 test station-hours**, XGBoost on original and standardized features both rounded to the lowest MAE (**19.84 µg/m³**), followed by Hist gradient boosting (**19.92**), LightGBM (**19.98**), Random Forest (**20.16**), AdaBoost (**20.49**) and CatBoost (**20.57**). The refitted decision tree (**21.22**), PCA + Ridge (**21.29**) and Ridge (**21.47**) also beat persistence (**22.92**) and seasonal climatology (**37.84**). [Forecast versus observation](results/forecast_agreement.png) · [All metrics](results/metrics.csv)
- XGBoost underestimated sustained peaks. During Guwahati’s January 2020 episode, observed PM2.5 averaged **384 µg/m³**, while the forecast averaged **148**. Each plot shows the highest complete 24-hour station average in two distinct cities. [2019 episodes](results/episodes_val.png) · [2020 episodes](results/episodes_test.png)

## Reproduce

First run the [decision tree benchmark](../../phase_3_-model_benchmarking/decision_tree/README.md) to save the validation tree and its test refit. With the Phase 2 features and Phase 3 forecasts available, run these commands from the repository root.

```bash
cd phase_4_-additional_analysis/B_data_prediction_visualization
python3 -m pip install -r requirements.txt
python3 run_B.py
```

The default run writes four figures and `metrics.csv` to `results/`. Each CSV row scores one model on all available station-hours in either 2019 validation or January–June 2020 testing. With saved forecasts, the run took about 18 seconds on the project Mac.

For data plots alone, use `python3 run_B.py --sections data`. Supply `phase 2 - preprocessing/data/features.parquet` or set `FEATURES_FILE`. To regenerate missing `predictions_{val,test}.parquet` files, run the matching Phase 3 script. [AdaBoost](../../phase_3_-model_benchmarking/boosting/01_adaboost.py) · [Hist gradient boosting](../../phase_3_-model_benchmarking/boosting/02_hist_gradient_boosting.py) · [XGBoost](../../phase_3_-model_benchmarking/boosting/03_xgboost.py) · [LightGBM](../../phase_3_-model_benchmarking/boosting/04_lightgbm.py) · [CatBoost](../../phase_3_-model_benchmarking/boosting/05_catboost.py) · [Random Forest](../../phase_3_-model_benchmarking/trees_and_pca/07_random_forest.py)

**Comparison protocol.** All models use identical station-hours within each split. Every learned model and the climatology baseline use 2015–18 for 2019 validation. For the single 2020 test, all of them refit on 2015–19 with the settings chosen on validation: decision tree, all five boosting models (AdaBoost, Hist gradient boosting, XGBoost, LightGBM, CatBoost), Random Forest, Ridge and PCA + Ridge (scaling and PCA included). Phase 4B loads `decision_tree_val.joblib` for validation and `decision_tree.joblib` for test. The [Phase 3 PCA script](../../phase_3_-model_benchmarking/pca/run_pca_analysis.py) produces split-specific forecasts for Ridge, Decision Tree, Random Forest, XGBoost and AdaBoost on standardized inputs and on 90% and 95% PCA projections. Persistence uses the current reading. Climatology uses historical means by station, target month and hour, with city and network fallbacks.
