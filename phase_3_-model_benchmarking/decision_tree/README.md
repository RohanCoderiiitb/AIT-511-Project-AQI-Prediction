# Decision tree benchmark

The tree forecasts each station’s hourly PM2.5 concentration 24 hours ahead. It uses **mean squared error (MSE)** to choose splits on the 2015–18 training data and to select hyperparameters on 2019 validation data. Squaring each error gives larger misses more weight.

## Result

The lowest 2019 validation MSE was **2,784.61 (µg/m³)²**, at a depth cap of **12** and a minimum of **1,000 training rows per leaf**. After refitting through 2019, the tree scored **1,165.52 (µg/m³)²** on the 2020 test. Its test MAE was **21.22 µg/m³**, a **7.4% reduction** from persistence (22.92 µg/m³). [Selected settings](best_params.json) · [Tuning trials](tuning.csv) · [Full comparison](comparison.csv)

## Run

From the repository root with the Phase 2 feature table and baseline scores available, use the following command.

```bash
python3 phase_3_-model_benchmarking/decision_tree/decision_tree.py
```

## Tuning and evaluation

1. For each minimum leaf size, fit an uncapped tree and compare reachable depth caps. Refine the depth search at the most promising leaf size.
2. Select the lowest validation MSE. Exact ties favor the smaller depth cap, then the larger minimum leaf size. `tuning.csv` records training and validation MSE and MAE for each trial. `tuning.png` plots MSE. `best_params.json` records the selected depth and minimum leaf size.
3. Score 2019 with the 2015–18 fit (`decision_tree_val.joblib`). Refit the same settings on 2015–19 and score January–June 2020 (`decision_tree.joblib`). Phase 4B loads the corresponding model for each period.
4. Compare both splits with persistence and seasonal climatology in `comparison.csv`. It reports MSE alongside MAE, RMSE, R², high-pollution error and warning metrics. `model_comparison.png` compares MSE.
