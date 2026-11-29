# Phase 2: Preprocessing (target-dependent)

**Task:** forecast **PM2.5 24 hours ahead** for each CPCB station, **hourly**, as **regression**
(a "Poor or worse" warning = forecast > 90 µg/m³, currently applied per hour).
**Data:** Kaggle *Air Quality Data in India 2015–2020* (`station_hour.csv`), **all years kept**.

## How to rerun (from this folder)
```
python 01_clean_faults.py          # faults -> data/clean.parquet
python 02_missing_values.py        # missingness tables + imputation comparison
python 03a_fetch_weather.py        # NASA POWER hourly weather (resumable)
python 03b_fetch_fires.py          # NASA FIRMS VIIRS yearly country files (resumable)
python 04a_fire_features.py        # fire counts around each city
python 04b_build_features.py       # final table -> data/features.parquet
python 05_baselines.py             # persistence + climatology
python 06_checks.py                # leakage / sanity checks
```
Put the Kaggle CSVs in `data/raw/` **one level above this folder** (the repo root). Needs pandas, numpy, pyarrow, requests. `data/` is not committed (large). The FIRMS key lives in `../.secrets/` (not committed; the yearly files used here don't need it).

## Final table: `data/features.parquet`
- **1,916,267 rows** (station × hour with a measured target) · **93 features** · no NaN
- Split: train 841,996 (2015-01 → 2018-12) · val 678,713 (2019) · test 391,681 (2020 H1) · 3,877 gap rows (unused)
- Feature groups (`tables/feature_list.csv`): other pollutants 18 · weather 17 · missing flags 11 · PM2.5 lags 10 · calendar 8 · festivals 7 · PM2.5 rolling 7 · fires 6 · location 4 · PM2.5 change 3 · fault flags 2

## Decisions and why

**Dropped columns:** Xylene (80% missing); AQI and AQI_Bucket (derived from the target, see `leakage_audit.md`).

**Sensor faults** (`tables/fault_report.csv`), turned into NaN rather than deleting rows:
| Rule | Effect |
|---|---|
| Exact zeros in NOx, CO, Benzene, Toluene → NaN (no other pollutant has zeros) | 5.6%, 8.7%, 22.7%, 20.2% of their readings |
| Values at the instrument ceiling (PM 1000) **kept** + `is_capped_*` flag | 182 PM2.5, 189 PM10 |
| Frozen sensor: ≥6 identical hours (PM) / ≥12 (gases) → NaN | PM2.5 0.47%, Benzene 3.0%, others < 1.4% |
| Spike: > 5× previous-24h median and +200, not confirmed by the city's other stations → NaN. Diwali, the day after and New Year are exempt (91 high readings on Diwali nights would otherwise have been removed) | PM2.5 2,355 (0.12%), PM10 810 |

**Missing values** (`tables/imputation_comparison.csv`): hid real 2019 values and refilled them.
| PM2.5, MAE (µg/m³) | ffill ≤3h | interpolation ≤3h | seasonal median | ffill → seasonal |
|---|---|---|---|---|
| single missing hour | 12.4 | **7.5** (look-ahead!) | 38.0 | 12.6 |
| 6-hour gap | 18.8 (fills 45%) | 16.8 (45%) | 39.3 | 28.8 (fills 87%) |
→ **Chosen: ffill up to 3h, then the train-period median for station × month × hour** (fallback city, then global), plus **missing flags**. Interpolation is more accurate but uses the *next* reading, which isn't available at forecast time, so it was rejected. The target is never imputed.
- PM2.5 missing by year: 2015 46% · 2016 55% · 2017 56% · 2018 18% · 2019 12% · 2020 14%.
- Missingness is **informative**: even *within the same station-year*, hours with PM2.5 missing have lower PM10 in 70% of station-years (median −29 µg/m³). So missing hours tend to be cleaner hours, and the flags are worth keeping.

**External data** (documented sources):
| Source | What | Alignment | Notes |
|---|---|---|---|
| NASA POWER (MERRA-2), hourly | 11 params: T2M, RH2M, QV2M, T2MDEW, WS2M, WS10M, WD10M, PRECTOTCORR, PS, ALLSKY_SFC_SW_DWN, CLOUD_AMT | City-centre point → its ~0.5° grid cell; UTC → IST (+5:30) → floored to the hour | Free, public. Nearby cities (Delhi/Gurugram, Kochi/Ernakulam) share a grid cell. Observed weather only up to t. |
| NASA FIRMS VIIRS S-NPP 375 m (yearly country files, India + Pakistan) | Vegetation-fire detections (type 0, nominal/high confidence), 2.77M after filtering | Haversine distance to the city centre; counts within 100/300 km over the past 24/72h | Open data. Sanity check: Oct–Nov fires within 300 km are highest for Amritsar, Chandigarh, Delhi (crop burning). |
| Festival calendar | Diwali, Dussehra, Holi (2015–2020) + New Year | Target date; days-to-festival clipped ±30 | Dates set by hand in `config.py` |
City coordinates are approximate city centres (`config.py`), since `stations.csv` has no lat/lon.

## Baselines (`tables/baselines.csv`): the scores every model must beat
| Split | Baseline | MAE | RMSE | R² | MAE top-10% hours | Warning F1 (>90) |
|---|---|---|---|---|---|---|
| val 2019 | **persistence** | **31.9** | 60.2 | 0.50 | 101.8 | 0.75 |
| val 2019 | climatology | 41.1 | 68.2 | 0.36 | 108.4 | 0.71 |
| test 2020 H1 | **persistence** | **22.9** | 38.9 | 0.47 | 62.3 | 0.66 |
| test 2020 H1 | climatology | 37.8 | 51.8 | 0.06 | 56.3 | 0.57 |
Persistence = "PM2.5 at t+24h equals PM2.5 now" (at a 24h horizon this is the same as "same hour yesterday"). Climatology uses 2015–18 means for val and 2015–19 means for test, matching the models, which are refitted on train + val before the single test score. It still does badly in 2020 because of the COVID lockdown shift.
Poor+ share of target hours: train 33% · val 26.5% · test 16.8%.

## Known limitations
- Coverage is sparse in 2015–2017. [Experiment D](../phase_4_-additional_analysis/D_robustness_sensitivity/results/D_summary.md) compares training on 2018 alone with longer histories.
- The 2020 test period includes the COVID lockdown and has a lower share of warning hours than 2019.
- Weather is city-level (~50 km grid), not station-level.
- The "Poor" threshold is applied per hour. The official CPCB category uses 24h averages.
