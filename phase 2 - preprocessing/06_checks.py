"""Step 6: automatic sanity / leakage checks on the final table. Output: tables/checks.csv"""
import numpy as np
import pandas as pd
import config as C

def main():
    f = pd.read_parquet(C.OUT / "features.parquet")
    c = pd.read_parquet(C.OUT / "clean.parquet", columns=["StationId", "Datetime", "PM2.5"])
    res = []
    # 1. target really is PM2.5 at t+24 h of the same station
    s = f.sample(50000, random_state=0)[["StationId", "Datetime", "y", "pm25_lag0", "miss_PM2.5"]]
    fut = s.assign(Datetime=s.Datetime + pd.Timedelta(hours=24)).merge(c, on=["StationId", "Datetime"], how="left")
    res.append(("target = cleaned PM2.5 at t+24h (50k sampled rows)", bool(np.allclose(fut["PM2.5"], s.y.values))))
    # 2. current PM2.5 feature equals the reading at t (when it was measured), not a later one
    now = s.merge(c, on=["StationId", "Datetime"], how="left")
    meas = now["miss_PM2.5"] == 0
    res.append(("pm25_lag0 = measured PM2.5 at t", bool(np.allclose(now.loc[meas, "pm25_lag0"], now.loc[meas, "PM2.5"]))))
    # 3. no feature is suspiciously close to the target (would hint at leakage)
    v = f[f.split == "val"]
    feats = [x for x in f.columns if x not in ("StationId", "City", "Datetime", "y", "split")]
    corr = v[feats].corrwith(v.y).abs().sort_values(ascending=False)
    res.append(("max |corr(feature, y)| on val < 0.9 (" + corr.index[0] + f" = {corr.iloc[0]:.3f})", bool(corr.iloc[0] < 0.9)))
    # 4. weather time zone: Delhi temperature should peak in the afternoon IST
    w = pd.read_parquet(C.OUT / "weather_hourly.parquet")
    peak = int(w[w.City == "Delhi"].groupby(w.Datetime.dt.hour).T2M.mean().idxmax())
    res.append((f"Delhi temperature peaks at {peak}:00 IST (expected 13-16)", 13 <= peak <= 16))
    # 5. splits are in time order with gaps
    rng = f.groupby("split").Datetime.agg(["min", "max"])
    ok = rng.loc["train", "max"] < rng.loc["val", "min"] - pd.Timedelta(hours=23) and rng.loc["val", "max"] < rng.loc["test", "min"] - pd.Timedelta(hours=23)
    res.append(("train < val < test with >= 24h gaps", bool(ok)))
    res.append(("no NaN in features", bool(not f[feats].isna().any().any())))
    res.append((f"rows >= 100k ({len(f)}) and features >= 50 ({len(feats)})", len(f) >= 100000 and len(feats) >= 50))
    out = pd.DataFrame(res, columns=["check", "passed"])
    out.to_csv(C.TABLES / "checks.csv", index=False)
    print(out.to_string(index=False))
    print("\ntop correlations with y on val:\n", corr.head(8).round(3).to_string())
    print(rng)

if __name__ == "__main__":
    main()
