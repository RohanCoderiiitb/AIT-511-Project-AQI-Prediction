# Phase 1 – Exploratory Data Analysis (target-agnostic)

This phase only observes the data: nothing is imputed, deleted or clipped. Cleaning choices are made in Phase 2.

## Contents
| Path | What it is |
|---|---|
| `eda_phase1.py` | Script that produces every table and figure in this folder |
| `eda_summary.md` | Written findings |
| `figures/` | Plots (missingness, seasonality, diurnal profiles, autocorrelation, distributions…) |
| `tables/` | CSV tables behind the findings |

## Data
Kaggle *Air Quality Data in India (2015–2020)* (CPCB station data, CC0 licence).
The raw CSVs are not committed because they are too large. Download them and put `station_hour.csv`, `station_day.csv` and `stations.csv` in `data/raw/` at the repo root.

## Rerun
```bash
cd "phase 1 - eda"
python eda_phase1.py --data ../data/raw --out .
```

## Decisions taken after Phase 1
| Choice | Decision |
|---|---|
| Target | PM2.5 |
| Granularity | Hourly (`station_hour.csv`, ~1.94M labelled rows; the daily file has under 100k labelled rows) |
| Horizon | 24 hours ahead |
| Framing | Regression |
