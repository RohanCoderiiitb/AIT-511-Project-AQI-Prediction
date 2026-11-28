# Experiment D: Robustness & Sensitivity Analysis

**Question:** how stable are the models when the data gets worse or changes: noisy sensors, faults, outages, less or older
training data, unseen stations and cities, a different year (COVID 2020), random seeds? And do they respond to inputs in a
physically sensible direction?

The same nine models as Experiment B are covered: AdaBoost, HistGradientBoosting, XGBoost, LightGBM, CatBoost, DecisionTree,
RandomForest, Ridge and PCA+Ridge. Every model is rebuilt from its saved Phase 3 tuned settings. Nothing is re-tuned, so
each change in performance is caused by the data, not by new hyperparameters. Persistence is reported next to them
wherever it applies.

**Where the settings come from.** All were selected by Phase 3 on 2019 **validation MSE**. The files are required: there
are no hard-coded fallback values, so a missing file stops the run instead of silently using old settings.

| Model | Phase 3 file |
|---|---|
| 5 boosting models | `boosting/results/<model>/metadata.json` (`best_params`, `n_trees`: fewest trees within 0.5% of the lowest val MSE) |
| RandomForest | `trees_and_pca/results/RandomForest/metadata.json` |
| DecisionTree | `decision_tree/best_params.json` |
| Ridge, PCA+Ridge | `pca/tables/ridge_alpha.json` (`Raw` and `PCA95`). StandardScaler (+ PCA keeping 95% of the variance) fitted on the training rows only, as in Phase 3 `pca/` and Experiment B |

XGBoost and CatBoost train on CUDA when PyTorch sees a GPU, as in Phase 3 (`--device cpu` to force CPU).
`results/tables/D0_models.csv` lists the exact settings and source file each model was rebuilt from. Cached reference
models are retrained automatically if the Phase 3 settings change.

## Run

```bash
cd "phase_4_-additional_analysis/D_robustness_sensitivity"
python run_D.py                                   # everything (resumable: rerun to continue)
python run_D.py --sections noise faults missing groups elastic time     # test-time + shift only (no retraining except references)
python run_D.py --sections years stations --models LightGBM XGBoost RandomForest
python run_D.py --row-cap 0                       # use all training rows (slower)
python run_D.py --n-jobs 8                        # threads per model (default: half the cores)
python run_D.py --device cpu                      # keep XGBoost/CatBoost off the GPU
```
**Runtime.** The reference models plus about 20 retraining conditions × 9 models. With the default 200k-row cap, expect
about 3 h on the Phase 3 laptop. AdaBoost (single-threaded) and RandomForest dominate the time. Every finished
(section, condition, model) is saved straight away and skipped on a rerun, so the run can be stopped and continued.
To go faster, use `--models` without AdaBoost, `--row-cap 100000`, or fewer `--station-seeds` / `--loco-n`.
Retrained models are deleted after scoring (pass `--keep-models` to keep them). The 9 reference models stay in `results/models/`.

**Why a row cap?** Each robustness comparison is between a stressed model and a reference trained the *same way*
(same tuned settings, same number of rows, stratified by station × month). A 200k cap makes the ~190 fits affordable without
changing the conclusions. State the cap in the report. Absolute MAEs are a little higher than the full-data Phase 3 models.

## What is tested

| Section | Stress | How (and why it is realistic) | Output |
|---|---|---|---|
| noise | sensor noise σ = 0–50% | multiplicative noise on each pollutant reading; σ/√w on w-hour means (averaging cancels independent noise); differences recomputed from the noisy lags. Weather: additive σ × train-sd | `D1_noise.csv`, `D01_noise` |
| faults | spikes and frozen sensors in 0–10% of rows | spike = current PM2.5 × U(3,6), capped at the 1000 instrument ceiling; rolling means/max/diffs updated consistently. Frozen = last 4 hours repeat the reading of 6 h ago | `D2_faults.csv`, `D02_faults` |
| missing | station outages 0–60% | **short** (≤ 3 h): Phase 2 forward-fills, so the current value becomes the previous hour's and flags turn on. **long** (≥ 4 h): forward fill is exhausted, so t…t−3 h become the train-period station × month × hour medians (the Phase 2 fallback), and rolling means are updated. **MNAR**: outage probability rises with the current PM2.5 level (sensors fail during extreme episodes, as the brief notes) | `D3_missing.csv`, `D03_missing` |
| groups | one feature group at a time | measured groups: 20% noise; weather: 0.2 sd; calendar/festival/location/flags: rows permuted jointly | `D4_*.csv`, `D04_group_sensitivity` |
| elastic | +Δ on one physical input | wind +1 m/s, temperature +2 °C, humidity +10 pp, rain +5 mm, fires ×2, PM2.5 +10%. Mean change of the forecast compared with the **expected physical sign** (✗ marks a disagreement) | `D5_elasticity.csv`, `D05_elasticity` |
| years | fewer / different training years | 2018 only, 2017–18, 2016–18, 2015–18 (reference), and 2015–17 (no recent year). Scored on 2019 and 2020 H1 (the robustness experiment planned in the Phase 2 README) | `D6_years.csv`, `D06_years` |
| stations | train on 25/50/75% of stations (2 random draws) | scored on 2019 for **seen** and **unseen** stations, which tests generalisation to new stations | `D7_stations.csv`, `D07_stations` |
| size | 5–50% of the training rows | learning curve | `D8_size.csv`, `D08_size` |
| seeds | seeds 1, 2 (+ 42) | spread caused by training randomness. Model differences smaller than ~2 sd are noise | `D9_*.csv`, `D09_seeds` |
| time | different period | reference on 2019, 2019 Jan–Jun, 2020 pre-lockdown, 2020 lockdown (from 25 Mar). **Adversarial validation** (can LightGBM tell 2015–18 rows from the new period? AUC 0.5 = same distribution) and **PSI** per input | `D10_*.csv`, `D10_time_shift` |
| space | new city / region | **leave-one-city-out** for the 5 largest cities (trained without the city, scored on its 2019 rows, compared with the reference on the *same* rows), plus North → South and South → North (split at 23.5°N) | `D11_*.csv`, `D11_space_shift` |

`D12_scorecard` collects one standard level of each stress per model (20% noise, 5% spikes, 40% long MNAR outages, 2018-only training,
unseen stations at 25%, LOCO mean, lockdown skill change) as % change in MAE. `results/D_summary.md` gives the key numbers of the run:
the most and least robust model per stress, the average robustness rank, sign checks, and seed spread.

## Design decisions (for the viva)
- **Test-time stresses use models trained on clean data.** That is the deployment situation: a trained model receiving bad inputs. They are scored on a fixed stratified 250k-row sample of 2019, with the same corruption for every model (same random seed), repeated twice.
- **Corruptions keep the features consistent.** A spike in the current reading also moves the rolling means, the 24 h max and the differences. An outage switches on the missing flags and uses the *same* imputation rule as Phase 2. Persistence sees the same corrupted reading.
- **Retraining never touches test-period choices.** Everything is scored on 2019 (and 2020 only for the years and time sections), with fixed settings.
- **Spatial generalisation** is tested with LOCO and regions because stations in one city are strongly correlated (see Experiment B, `B05`). Note that `station_code` / `city_code` values of a held-out city were never seen in training. Tree models then fall back on the other features (lat/lon, weather, lags).
- **Elasticity is not causal.** It describes the model's response to a one-input change with everything else fixed, which can create unrealistic combinations (for example, wind changes but the 24 h mean wind does not). Use it as a sanity check of the learned direction, not as an effect size.
