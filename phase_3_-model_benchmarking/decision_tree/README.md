# Decision tree benchmark

The regression tree predicts each station’s hourly PM2.5 concentration 24 hours ahead. Its test mean absolute error (MAE) was **21.87 µg/m³**, a **4.6% reduction** over persistence, which uses the current reading as tomorrow’s forecast.

## Setup and run

From the repository root, with the prepared dataset at `phase 2 - preprocessing/data/features.parquet`:

```bash
python -m pip install pandas pyarrow scikit-learn matplotlib joblib
python phase_3_-model_benchmarking/decision_tree/decision_tree.py
```

## Training and tuning

All fits use 93 features and the 2015–2018 training rows. We select the lowest 2019 validation MAE, breaking exact ties in favor of a smaller depth cap and then a larger minimum leaf size.

1. Fit an uncapped tree for each minimum leaf size (1, 10, 50, 150, 300, 500, 1,000, 2,500 and 10,000). The measured depth tells us when increasing the cap stops changing the fit.
2. Compare depth caps of 4, 8, 12, 16, 20, 24 and 32 wherever reachable. At the best leaf size, fit every integer depth through its uncapped depth and one higher cap to verify the plateau.
3. Score the selected model against persistence and seasonal climatology on January–June 2020. This period was also scored in earlier benchmarks. The tuning criterion uses 2019 only.

**Selected: maximum depth 16, minimum leaf size 1,000.** At that leaf size the uncapped tree reached depth 17. A cap of 20 produced the same depth and validation MAE as the uncapped fit. Depths 13, 16 and 17 scored 29.39864, 29.39863 and 29.39874 µg/m³ respectively, so the advantage of 16 on this split is negligible. [Tuning plot](tuning.png) · [Trial scores and uncapped depths](tuning.csv)

## Results

| Model | Validation MAE (µg/m³) | Test MAE (µg/m³) |
|---|---:|---:|
| Decision tree | **29.40** | **21.87** |
| Persistence | 31.85 | 22.92 |
| Seasonal climatology | 41.14 | 46.62 |

[Model comparison plot](model_comparison.png) · [Full metrics, including high-pollution hours](comparison.csv) · [Saved decision tree](decision_tree.joblib)
