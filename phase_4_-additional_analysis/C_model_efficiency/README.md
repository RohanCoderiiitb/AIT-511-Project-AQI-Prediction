# Part C · Model efficiency

Run from the repository root with the Phase 2 feature table in its default location. Use the existing project environment or install the listed requirements.

```sh
part=phase_4_-additional_analysis/C_model_efficiency
../venv/bin/python -m pip install -r "$part/requirements.txt"
../venv/bin/python "$part/run_C.py" --quick
caffeinate -i ../venv/bin/python -u "$part/run_C.py"
```

Quick mode uses a seeded sample of 3,000 rows per split and writes to quick-results. The full benchmark writes to results. Each run measures fresh fits using Phase 3 settings. The validation and test scores both use models fitted only on the training split. PCA+LightGBM uses a standardized 95%-variance projection with the tuned LightGBM settings. AdaBoost uses up to 300,000 uniformly sampled training rows. Models share a seeded training order.

- core.csv reports validation MAE and RMSE, held-out test MAE, training wall time, process memory growth during fit, compressed serialized size and inference timings. Memory is sampled every 20 ms. Batch inference is the median of three measurements. Single-row latency uses up to 100 calls.
- scaling.csv compares quarter, half and full training sizes at the requested thread count and measures the full size with one thread. Scaling and tree-budget predictions use the same full validation split as the core benchmark. The validation_rows column records its size. Earlier CSVs without this column used the first 50,000 rows (11 stations in the full run).
- tree_budget.csv compares predictions from 10%, 25%, 50% and 100% of fitted ensemble trees. The 100% prediction is checked against the normal prediction path.
- summary.md and accuracy_vs_cost.png summarize the run. Use --jobs to set the thread limit, --models to select estimators, and --features for another parquet location.
