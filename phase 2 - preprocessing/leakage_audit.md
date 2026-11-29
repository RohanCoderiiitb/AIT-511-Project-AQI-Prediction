# Leakage audit

**Task:** predict PM2.5 at a station **24 hours ahead** (t+24h), hourly, regression.
**Rule:** a feature is allowed only if its value is known at forecast time *t*, or is known in advance (calendar).

| Feature group | Columns | Safe for t+24h? | Why / how it was made safe |
|---|---|---|---|
| AQI, AQI_Bucket | dropped | ❌ excluded | AQI is computed from the pollutant sub-indices, including PM2.5 (our target). Hourly AQI(t) is a 24h rolling index over t−23…t, so strictly it does not look ahead. It is still excluded: the brief requires excluding columns computed from the target, its values are inconsistent (up to 3133 vs an official max of 500), and our own 24h rolling means carry the same information. |
| Target PM2.5 at t+24h | `y` | — (target) | Built with a per-station `shift(-24)` on cleaned, **never imputed** PM2.5. Rows without a measured target are dropped. |
| Current PM2.5 and lags | `pm25_lag0…lag168` | ✅ | Readings at t, t−1h … t−168h. Lags are computed per station on a regular hourly grid, so they never mix stations. |
| PM2.5 rolling stats / changes | `pm25_mean*`, `std/max/min24h`, `pm25_diff*` | ✅ | Trailing windows that **end at t** (inclusive) and never include t+1 or later. |
| Other pollutants | `*_now`, `*_lag24`, `*_mean24h` | ✅ | Measured at or before t. (Same-time readings are only a problem when the target is at the same time t.) |
| Missing / ceiling flags | `miss_*`, `is_capped_*` | ✅ | Describe readings at t. |
| Imputed feature values | (inside the pollutant features) | ✅ | Forward fill (past only) + medians **fitted on train years only**. Linear interpolation was tested and was more accurate, but it was **rejected** because it uses the next reading (look-ahead). |
| Fault cleaning | — | ✅ | Spike detection compares with the median of the **previous** 24h and with other stations **at the same hour**. No future values are used. |
| Weather | `wx_*` | ✅ | NASA POWER **observed** weather at t and trailing 24h summaries. We do **not** use weather at t+24h; doing so would be a nowcast. Forecast weather was not used. |
| Fires | `fire_*` | ✅ | VIIRS detections within 100/300 km summed over the past 24/72h (window ends at t). Archive data is used; in real time FIRMS publishes within ~3h, so the most recent hours would be slightly incomplete. |
| Calendar | `hour_*`, `doy_*`, `month`, `dayofweek`, `is_weekend`, `season` | ✅ | Of the **target** time t+24h: known in advance. |
| Festivals | `days_from_*`, `is_*_window`, `is_newyear` | ✅ | Festival dates are published years in advance. |
| Location | `station_code`, `city_code`, `lat`, `lon` | ✅ | Static. Setup = forecasting for **known stations**, not for new cities. |
| Train/val/test | `split` | ✅ | Chronological: train ≤ 2018-12-31, val 2019, test 2020 H1, with a **24h gap** before val and test so that no training target falls inside a later period. Imputation medians use 2015–18. For validation, climatology, scaling and PCA also use 2015–18. The main benchmark refits those three transformations or estimates through 2019 for the 2020 test. |

**Automatic checks** (`06_checks.py`, `tables/checks.csv`) all pass: the target equals the measured PM2.5 at t+24h; `pm25_lag0` equals the reading at t; the highest correlation of any feature with the target is 0.75 (pm25_lag0), so nothing looks suspiciously perfect; splits are ordered with gaps; and the weather time-zone conversion is correct (Delhi temperature peaks at 13:00 IST).
