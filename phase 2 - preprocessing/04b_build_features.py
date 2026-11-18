"""Step 4b: build the model-ready table.

Row     = one station at forecast time t.
Target  = y = PM2.5 at t + 24 h (cleaned, never imputed). Rows without a target are dropped.
Rule    = every feature uses information available at time t (or known in advance, like the calendar).

Feature imputation (decided in 02_missing_values.py; interpolation rejected because it looks ahead):
  forward fill up to 3 h, then median for station x month x hour (TRAIN years only), falling back
  to city x month x hour, then month x hour. Missing flags record where a value was not measured.
Weather: observed NASA POWER weather up to time t only (no weather at t+24 h).
Outputs: data/features.parquet, tables/feature_list.csv
"""
import numpy as np
import pandas as pd
import config as C

P = C.POLLUTANTS

def seasonal_fill(x, st, ci, mo, hr, train_mask):
    """Fill NaN with train-period median: station x month x hour -> city x month x hour -> month x hour."""
    x = x.copy()
    for keys, size in (((st, mo, hr), (st.max() + 1, 13, 24)), ((ci, mo, hr), (ci.max() + 1, 13, 24)),
                       ((np.zeros_like(mo), mo, hr), (1, 13, 24))):
        flat = np.ravel_multi_index(keys, size)
        tr = train_mask & ~np.isnan(x_orig_cache[0])
        med = pd.Series(x_orig_cache[0][tr]).groupby(flat[tr]).median()
        table = np.full(np.prod(size), np.nan, dtype="float32"); table[med.index.values] = med.values
        nan = np.isnan(x)
        x[nan] = table[flat[nan]]
    return x

x_orig_cache = [None]

def main():
    df = pd.read_parquet(C.OUT / "clean.parquet")
    df["month"] = df.Datetime.dt.month.astype("int8"); df["hour"] = df.Datetime.dt.hour.astype("int8")
    sid = df.StationId
    pos = df.groupby("StationId").cumcount().values          # hours since the station's first row
    train_mask = (df.Datetime <= C.TRAIN_END).values
    st = sid.astype("category").cat.codes.values.astype("int64")
    ci = df.City.astype("category").cat.codes.values.astype("int64")
    mo = df.month.values.astype("int64"); hr = df.hour.values.astype("int64")

    # target (from cleaned PM2.5, NOT imputed)
    df["y"] = df.groupby("StationId")["PM2.5"].shift(-C.HORIZON).astype("float32")
    df["target_time"] = df.Datetime + pd.Timedelta(hours=C.HORIZON)
    keep = (df.y.notna().values & (pos >= 168) & (df.Datetime <= pd.Timestamp("2020-06-30 00:00")).values)

    feats, groups = {}, {}
    def add(name, values, group):
        v = np.asarray(values, dtype="float32")
        feats[name] = v[keep] if len(v) == len(keep) else v
        groups[name] = group

    # missing flags (before any filling) + ceiling flags
    for p in P:
        add(f"miss_{p}", df[p].isna(), "missing flags")
    add("is_capped_pm25", df["is_capped_pm25"], "fault flags"); add("is_capped_pm10", df["is_capped_pm10"], "fault flags")

    # impute features
    filled = {}
    for p in P:
        x_orig_cache[0] = df[p].values.astype("float32")
        s = df[p].groupby(sid).ffill(limit=3).values.astype("float32")
        filled[p] = seasonal_fill(s, st, ci, mo, hr, train_mask)
        df.drop(columns=p, inplace=True)

    def lag(x, k):
        out = np.roll(x, k).astype("float32"); out[pos < k] = np.nan; return out
    def roll(x, w, fn):
        r = getattr(pd.Series(x).rolling(w, min_periods=w), fn)().values.astype("float32")
        r[pos < w - 1] = np.nan; return r

    pm = filled["PM2.5"]
    for k in (0, 1, 2, 3, 6, 12, 24, 48, 72, 168):
        add(f"pm25_lag{k}", lag(pm, k) if k else pm, "PM2.5 lags")
    for w in (6, 24, 72, 168):
        add(f"pm25_mean{w}h", roll(pm, w, "mean"), "PM2.5 rolling")
    add("pm25_std24h", roll(pm, 24, "std"), "PM2.5 rolling")
    add("pm25_max24h", roll(pm, 24, "max"), "PM2.5 rolling")
    add("pm25_min24h", roll(pm, 24, "min"), "PM2.5 rolling")
    for k in (1, 3, 24):
        add(f"pm25_diff{k}h", pm - lag(pm, k), "PM2.5 change")
    for p in P[1:]:
        add(f"{p.lower()}_now", filled[p], "other pollutants")
    for p in ("PM10", "NO2", "CO"):
        add(f"{p.lower()}_lag24", lag(filled[p], 24), "other pollutants")
    for p in ("PM10", "NO2", "CO", "SO2", "O3"):
        add(f"{p.lower()}_mean24h", roll(filled[p], 24, "mean"), "other pollutants")

    # weather at t (+ past-24h summaries), by city
    w = pd.read_parquet(C.OUT / "weather_hourly.parquet").sort_values(["City", "Datetime"])
    g = w.groupby("City")
    w["wd_sin"] = np.sin(np.radians(w.WD10M)); w["wd_cos"] = np.cos(np.radians(w.WD10M))
    w["rain_24h"] = g.PRECTOTCORR.transform(lambda s: s.rolling(24, min_periods=1).sum())
    w["ws10_mean24h"] = g.WS10M.transform(lambda s: s.rolling(24, min_periods=1).mean())
    w["rh_mean24h"] = g.RH2M.transform(lambda s: s.rolling(24, min_periods=1).mean())
    w["t2m_change24h"] = w.T2M - g.T2M.shift(24)
    w["ps_change24h"] = w.PS - g.PS.shift(24)
    wcols = ["T2M", "RH2M", "QV2M", "T2MDEW", "WS2M", "WS10M", "wd_sin", "wd_cos", "PRECTOTCORR", "PS",
             "ALLSKY_SFC_SW_DWN", "CLOUD_AMT", "rain_24h", "ws10_mean24h", "rh_mean24h", "t2m_change24h", "ps_change24h"]
    m = df[["City", "Datetime"]].merge(w[["City", "Datetime"] + wcols], on=["City", "Datetime"], how="left")
    for c in wcols:
        add("wx_" + c.lower(), m[c].values, "weather (observed, up to t)")

    # fires
    fr = pd.read_parquet(C.OUT / "fire_features.parquet")
    m = df[["City", "Datetime"]].merge(fr, on=["City", "Datetime"], how="left")
    for c in [c for c in fr.columns if c.startswith("fire_")]:
        add(c, m[c].fillna(0).values, "fires (past 24-72 h)")

    # calendar of the TARGET time (known in advance) -- computed on kept rows only
    tt = df.target_time[keep].reset_index(drop=True)
    add("hour_sin", np.sin(2 * np.pi * tt.dt.hour / 24), "calendar (target time)")
    add("hour_cos", np.cos(2 * np.pi * tt.dt.hour / 24), "calendar (target time)")
    add("doy_sin", np.sin(2 * np.pi * tt.dt.dayofyear / 365.25), "calendar (target time)")
    add("doy_cos", np.cos(2 * np.pi * tt.dt.dayofyear / 365.25), "calendar (target time)")
    add("month", tt.dt.month, "calendar (target time)")
    add("dayofweek", tt.dt.dayofweek, "calendar (target time)")
    add("is_weekend", tt.dt.dayofweek >= 5, "calendar (target time)")
    season = tt.dt.month.map({12: 0, 1: 0, 2: 0, 3: 1, 4: 1, 5: 1, 6: 2, 7: 2, 8: 2, 9: 2, 10: 3, 11: 3})
    add("season", season, "calendar (target time)")   # 0 winter, 1 summer, 2 monsoon, 3 post-monsoon
    td = tt.dt.normalize()
    for fest, dates in C.FESTIVALS.items():
        d = pd.to_datetime(dates).values
        diff = (td.values[:, None] - d[None, :]) / np.timedelta64(1, "D")
        near = diff[np.arange(len(td)), np.abs(diff).argmin(1)]
        add(f"days_from_{fest}", np.clip(near, -30, 30), "festivals (target date)")
        add(f"is_{fest}_window", (near >= -1) & (near <= 1), "festivals (target date)")
    add("is_newyear", (tt.dt.month == 1) & (tt.dt.day == 1), "festivals (target date)")

    # location
    add("station_code", st, "location")
    add("city_code", ci, "location")
    add("lat", df.City.map(lambda c: C.CITY_COORDS[c][0]), "location")
    add("lon", df.City.map(lambda c: C.CITY_COORDS[c][1]), "location")

    import pyarrow as pa, pyarrow.parquet as pq
    t = pd.Series(df.Datetime.values[keep])
    split = np.select([t <= pd.Timestamp(C.TRAIN_END),
                       (t >= pd.Timestamp(C.VAL_START)) & (t <= pd.Timestamp(C.VAL_END)),
                       t >= pd.Timestamp(C.TEST_START)], ["train", "val", "test"], "gap")
    cols = {"StationId": sid.values[keep], "City": df.City.values[keep], "Datetime": t.values,
            "y": df.y.values[keep].astype("float32"), "split": split}
    cols.update(feats)
    pq.write_table(pa.table(cols), C.OUT / "features.parquet")
    print("rows", int(keep.sum()), "features", len(groups))
    print(pd.Series(split).value_counts().to_string())
    fl = pd.DataFrame({"feature": list(groups), "group": list(groups.values())})
    fl.to_csv(C.TABLES / "feature_list.csv", index=False)
    print(fl.group.value_counts().to_string())
    na = {k: round(100 * float(np.isnan(v).mean()), 3) for k, v in feats.items() if np.isnan(v).any()}
    print("features with NaN %:", na)

if __name__ == "__main__":
    main()
