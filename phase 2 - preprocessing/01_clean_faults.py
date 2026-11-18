"""Step 1: load hourly station data and treat sensor faults.

Rules (all decided from the Phase 1 EDA):
  1. Drop Xylene (80% missing) and AQI / AQI_Bucket (derived from the target).
  2. Exact zeros in NOx, CO, Benzene, Toluene -> NaN (no other pollutant has any zeros).
  3. Values at the instrument ceiling (PM 1000, SO2 200, gases 500) are KEPT and flagged.
  4. Frozen sensors: >= 6 identical consecutive hours (PM2.5/PM10) or >= 12 (gases) -> NaN.
     Runs sitting at the ceiling are exempt (saturated, not frozen).
  5. Spikes in PM2.5/PM10, detected with PAST data only (no look-ahead):
       value > 5 x median of the previous 24h  AND  value - that median > 200
       AND it is not confirmed by the other stations of the same city at the same hour
       (confirmed = value < 3 x their median). Single-station cities need value > 8 x median.
     Confirmed city-wide jumps (smog episodes) are kept. Diwali night, the day after and
     New Year's Day are exempt (very local firecracker spikes are real there).
Output: data/clean.parquet + tables/fault_report.csv
"""
import numpy as np
import pandas as pd
import config as C

def main():
    dt = {p: "float32" for p in C.POLLUTANTS}
    df = pd.read_csv(C.RAW / "station_hour.csv", usecols=["StationId", "Datetime"] + C.POLLUTANTS,
                     dtype=dt, parse_dates=["Datetime"])
    st = pd.read_csv(C.RAW / "stations.csv", encoding="utf-8-sig")[["StationId", "City"]]
    df = df.merge(st, on="StationId", how="left").sort_values(["StationId", "Datetime"]).reset_index(drop=True)
    sid = df["StationId"]
    report = []

    def log(p, rule, n):
        report.append({"pollutant": p, "rule": rule, "values_affected": int(n),
                       "pct_of_present": round(100 * n / max(df[p].notna().sum(), 1), 3)})

    # 2. zeros
    for p in C.ZERO_AS_MISSING:
        m = df[p] == 0
        log(p, "zero -> NaN", m.sum()); df.loc[m, p] = np.nan

    # 3. ceiling flags
    for p in ["PM2.5", "PM10"]:
        flag = "is_capped_" + p.replace(".", "").lower()
        df[flag] = (df[p] >= C.CAPS[p]).astype("int8")
        log(p, "at ceiling (kept, flagged)", df[flag].sum())

    # 4. frozen runs
    for p in C.POLLUTANTS:
        x = df[p]
        new_run = (x != x.shift()) | (sid != sid.shift()) | x.isna()
        g = new_run.cumsum()
        run_len = g.map(g.value_counts())
        cap = C.CAPS.get(p, C.GAS_CAP)
        m = x.notna() & (run_len >= C.FLAT_RUN_HOURS.get(p, C.FLAT_RUN_HOURS_DEFAULT)) & (x < cap)
        log(p, "frozen run -> NaN", m.sum()); df.loc[m, p] = np.nan

    # 5. spikes (past-only reference)
    n_city = df.groupby("City")["StationId"].transform("nunique")
    for p in ["PM2.5", "PM10"]:
        x = df[p]
        med24 = (x.groupby(sid).shift(1).groupby(sid)
                 .rolling(24, min_periods=6).median().reset_index(level=0, drop=True))
        # same-hour median of the city (includes the station itself; excluding it barely changes it)
        city_sum = df.groupby(["City", "Datetime"])[p].transform("sum")
        city_cnt = df.groupby(["City", "Datetime"])[p].transform("count")
        others = (city_sum - x.fillna(0)) / (city_cnt - x.notna().astype(int)).replace(0, np.nan)
        jump = (x > 5 * med24) & (x - med24 > 200)
        unconfirmed = others.isna() | (x > 3 * others)
        single = n_city == 1
        exempt = df["Datetime"].dt.normalize().isin(pd.to_datetime(C.SPIKE_EXEMPT_DAYS))
        m = jump & unconfirmed & (~single | (x > 8 * med24)) & ~exempt
        log(p, "unconfirmed spike -> NaN", m.sum()); df.loc[m, p] = np.nan

    df.to_parquet(C.OUT / "clean.parquet", index=False)
    rep = pd.DataFrame(report)
    rep.to_csv(C.TABLES / "fault_report.csv", index=False)
    print(rep.to_string(index=False))
    print("rows", len(df), "| PM2.5 present", int(df["PM2.5"].notna().sum()))

if __name__ == "__main__":
    main()
