# Air Atlas · Forecasting PM2.5 in India

Air Atlas forecasts hourly PM2.5 concentrations at Indian monitoring stations 24 hours ahead. The project uses CPCB station observations, historical weather, regional fire detections and calendar features. It evaluates both concentration error in µg/m³ and the ability to flag hours above 90 µg/m³.

## Explore the results

Open `dashboard/index.html` directly or with VS Code Live Server. In **Model Comparison**, use the **Experiment** dropdown to switch views. The dashboard bundles its results and LightGBM forecast model, so exploring it requires no Python setup. Forecast Lab opens with a station, target date (IST) and model selector. It uses the held-out 2020 test split and averages 24 archived hourly predictions for each complete target day and shows the corresponding PM2.5 category. Expand **Try a custom hourly forecast** to run the fitted boosting models, decision tree, random forest, Ridge, PCA + Ridge, or persistence on a scenario or feature row. The two Ridge choices use the Phase 4D reference fits. Additional models load on first use. Rebuild those browser assets with `python3 dashboard/export_custom.py` using the project ML dependencies.

After updating the underlying results, run `python3 dashboard/refresh.py` for the overview, comparison tables and browser model. For the station archive, use the Phase 4B environment and inputs and run `python3 dashboard/refresh_forecasts.py` from the repository root.

The main benchmark trains on 2015–2018, selects settings on 2019, then refits through 2019 for the January–June 2020 test. On 391,681 test station-hours, XGBoost achieved a mean absolute error of **19.84 µg/m³**, compared with **22.92 µg/m³** for persistence, which forecasts the current concentration for the same hour tomorrow. The efficiency experiment uses a training-only fit so its test scores answer a different question. [Validation and test metrics](phase_4_-additional_analysis/B_data_prediction_visualization/results/metrics.csv)

## Reproduce the analysis

| Stage | Inputs and outputs |
|---|---|
| [Exploratory analysis](<phase 1 - eda/README.md>) | Summarizes station coverage, missing readings and seasonal patterns from the raw hourly and daily observations. |
| [Preprocessing](<phase 2 - preprocessing/README.md>) | Cleans sensor faults, joins weather and fires, builds the 93-feature station-hour table and evaluates persistence and climatology. |
| [Model benchmarking](phase_3_-model_benchmarking/) | Fits a decision tree, random forest and five boosting models. The PCA experiment compares scaled inputs with components retaining 90% or 95% of training variance. |
| [Prediction visualization](phase_4_-additional_analysis/B_data_prediction_visualization/README.md) | Aligns forecasts by station and issue time to compare errors and examine pollution episodes. |
| [Model efficiency](phase_4_-additional_analysis/C_model_efficiency/README.md) | Measures training time, memory, model size and prediction latency alongside forecast accuracy. |
| [Robustness and sensitivity](phase_4_-additional_analysis/D_robustness_sensitivity/README.md) | Tests sensor faults, missing inputs, shorter training histories and transfer to unseen locations. |

For a fresh run, obtain the raw CSVs listed in Phase 1 and follow Phase 2 to build `phase 2 - preprocessing/data/features.parquet`. Run the [boosting benchmarks](phase_3_-model_benchmarking/boosting/README.md), [decision tree](phase_3_-model_benchmarking/decision_tree/README.md) and [random forest](phase_3_-model_benchmarking/trees_and_pca/07_random_forest.py) before the [PCA analysis](phase_3_-model_benchmarking/pca/run_pca_analysis.py), which reuses their selected settings. The Phase 4 guides list the inputs and commands for each experiment.
