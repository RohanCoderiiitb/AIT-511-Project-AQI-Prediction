"""Step 4a: hourly fire counts around each city (past-only windows).

For every city: number of VIIRS vegetation-fire detections (and their total fire radiative power)
within 100 km and 300 km, summed over the previous 24 h and 72 h (window ends at t, inclusive).
Satellite overpasses are only ~2 per day, so counts are summed over windows, not used per hour.
Output: data/fire_features.parquet  (City, Datetime, fire_* columns)
"""
import numpy as np
import pandas as pd
import config as C

def main():
    f = pd.read_parquet(C.OUT / "fires.parquet")
    hours = pd.date_range("2014-12-28", "2020-07-02 23:00", freq="h")
    f = f[(f.Datetime >= hours[0]) & (f.Datetime <= hours[-1])]
    lat = np.radians(f.latitude.values.astype("float64")); lon = np.radians(f.longitude.values.astype("float64"))
    hidx = ((f.Datetime - hours[0]) / pd.Timedelta("1h")).astype(int).values
    out = []
    for city, (clat, clon) in C.CITY_COORDS.items():
        a, b = np.radians(clat), np.radians(clon)
        d = 6371 * 2 * np.arcsin(np.sqrt(np.sin((lat - a) / 2) ** 2 + np.cos(a) * np.cos(lat) * np.sin((lon - b) / 2) ** 2))
        res = {"City": city, "Datetime": hours}
        for r in (100, 300):
            m = d <= r
            cnt = np.bincount(hidx[m], minlength=len(hours)).astype("float32")
            frp = np.bincount(hidx[m], weights=f.frp.values[m], minlength=len(hours)).astype("float32")
            for w in (24, 72):
                res[f"fire_cnt_{r}km_{w}h"] = pd.Series(cnt).rolling(w, min_periods=1).sum().values
            res[f"fire_frp_{r}km_24h"] = pd.Series(frp).rolling(24, min_periods=1).sum().values
        out.append(pd.DataFrame(res))
    out = pd.concat(out, ignore_index=True)
    fc = [c for c in out.columns if c.startswith("fire_")]
    out[fc] = out[fc].astype("float32")
    out.to_parquet(C.OUT / "fire_features.parquet", index=False)
    s = out[out.Datetime.dt.month.isin([10, 11])].groupby("City")["fire_cnt_300km_24h"].mean().sort_values(ascending=False)
    print("Oct-Nov mean fires within 300 km / 24h (top 8):\n", s.head(8).round(1).to_string())

if __name__ == "__main__":
    main()
