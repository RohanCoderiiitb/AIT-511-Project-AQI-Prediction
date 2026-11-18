"""Step 2: missingness analysis + comparison of imputation methods.

(a) Missingness of each pollutant by station x year (table).
(b) Confounding check: is "PM2.5 missing" linked to lower PM10 *within* a station-year?
(c) Imputation comparison. Real values from 2019 (validation year) are hidden on purpose,
    filled by each method, and the error is measured. Two masking patterns:
    single hours and 6-hour blocks (sensor outages are usually blocks).
    Methods:
      ffill_3h      forward fill, at most 3 hours           -> uses past only (leakage-safe)
      interp_3h     linear interpolation, gaps <= 3 hours   -> uses the NEXT reading (look-ahead!)
      seasonal      median for station x month x hour, fit on TRAIN years only (leakage-safe)
      ffill+seasonal  ffill_3h, then seasonal for what is left (leakage-safe)
Outputs: tables/missing_by_station_year.csv, tables/missing_confounding.csv,
         tables/imputation_comparison.csv
"""
import numpy as np
import pandas as pd
import config as C

rng = np.random.default_rng(42)

def seasonal_table(train):
    return train.groupby(["StationId", "month", "hour"])[C.POLLUTANTS].median()

def apply_method(s, method, seas):
    """s: one station-pollutant series (hourly, regular) with hidden values as NaN."""
    if method == "ffill_3h":
        return s.ffill(limit=3)
    if method == "interp_3h":
        return s.interpolate(limit=3, limit_area="inside")
    if method == "seasonal":
        return s.fillna(seas)
    if method == "ffill+seasonal":
        return s.ffill(limit=3).fillna(seas)

def main():
    df = pd.read_parquet(C.OUT / "clean.parquet")
    df["year"] = df.Datetime.dt.year; df["month"] = df.Datetime.dt.month; df["hour"] = df.Datetime.dt.hour

    # (a) missingness by station x year
    miss = df.groupby(["StationId", "City", "year"])[C.POLLUTANTS].apply(lambda g: g.isna().mean().mul(100).round(1))
    miss.to_csv(C.TABLES / "missing_by_station_year.csv")
    print("PM2.5 % missing by year:\n", df.groupby("year")["PM2.5"].apply(lambda s: round(100*s.isna().mean(),1)).to_string())

    # (b) confounding: PM10 median when PM2.5 missing vs present, overall vs within station-year
    d = df[df.PM10.notna()].copy(); d["pm25_missing"] = d["PM2.5"].isna()
    overall = d.groupby("pm25_missing").PM10.median()
    sy = d.groupby(["StationId", "year", "pm25_missing"]).PM10.median().unstack()
    sy = sy.dropna()
    within = (sy[True] - sy[False])
    conf = pd.DataFrame({"comparison": ["overall median PM10 (PM2.5 present)", "overall median PM10 (PM2.5 missing)",
                                        "within station-year: median of (missing - present)",
                                        "within station-year: share where missing is lower"],
                         "value": [overall[False], overall[True], within.median(), (within < 0).mean()]})
    conf.to_csv(C.TABLES / "missing_confounding.csv", index=False)
    print(conf.to_string(index=False), "\n station-years compared:", len(sy))

    # (c) imputation comparison
    train = df[df.Datetime <= C.TRAIN_END]
    seas_all = seasonal_table(train)
    test = df[df.year == 2019].copy()
    rows = []
    for pattern, block in [("single hour", 1), ("6-hour block", 6)]:
        for p in C.POLLUTANTS:
            truth_idx = []
            hidden = test[p].copy()
            present = np.flatnonzero(hidden.notna().values)
            starts = rng.choice(present, size=min(20000, len(present) // 20), replace=False)
            idx = np.unique(np.clip(starts[:, None] + np.arange(block), 0, len(hidden) - 1).ravel())
            idx = idx[hidden.iloc[idx].notna().values]
            truth = hidden.iloc[idx].values
            hidden.iloc[idx] = np.nan
            seas = seas_all[p].reindex(pd.MultiIndex.from_arrays([test.StationId, test.month, test.hour])).values
            seas = pd.Series(seas, index=test.index)
            for method in ["ffill_3h", "interp_3h", "seasonal", "ffill+seasonal"]:
                filled = hidden.groupby(test.StationId, group_keys=False).apply(
                    lambda s: apply_method(s, method, seas.loc[s.index]))
                f = filled.iloc[idx].values
                ok = ~np.isnan(f)
                rows.append({"pattern": pattern, "pollutant": p, "method": method,
                             "coverage_pct": round(100 * ok.mean(), 1),
                             "MAE": round(float(np.mean(np.abs(f[ok] - truth[ok]))), 2) if ok.any() else np.nan,
                             "leakage_safe": method != "interp_3h"})
    res = pd.DataFrame(rows)
    res.to_csv(C.TABLES / "imputation_comparison.csv", index=False)
    piv = res.pivot_table(index=["pattern", "pollutant"], columns="method", values=["MAE", "coverage_pct"])
    print(piv.round(1).to_string())

if __name__ == "__main__":
    main()
