"""Step 3a: download hourly weather from NASA POWER for every city (one point per city).

Source : NASA POWER (https://power.larc.nasa.gov), MERRA-2 based meteorology, ~0.5 x 0.625 deg grid.
Access : public API, no login. Requested in UTC, converted to IST (UTC+5:30) and then floored to the
         CPCB hourly stamp. Downloaded per city per year (cached; re-running skips finished files).
Output : data/weather/<City>_<year>.csv  and  data/weather_hourly.parquet
"""
import json, time
import pandas as pd
import requests
import config as C

PARAMS = ["T2M", "RH2M", "QV2M", "T2MDEW", "WS2M", "WS10M", "WD10M",
          "PRECTOTCORR", "PS", "ALLSKY_SFC_SW_DWN", "CLOUD_AMT"]
URL = "https://power.larc.nasa.gov/api/temporal/hourly/point"
DIR = C.OUT / "weather"; DIR.mkdir(parents=True, exist_ok=True)

def fetch(city, lat, lon, year):
    f = DIR / f"{city}_{year}.csv"
    if f.exists():
        return
    start = "20141230" if year == 2015 else f"{year}0101"
    end = "20200702" if year == 2020 else f"{year}1231"
    q = dict(parameters=",".join(PARAMS), community="RE", longitude=lon, latitude=lat,
             start=start, end=end, format="JSON", **{"time-standard": "UTC"})
    for attempt in range(4):
        try:
            r = requests.get(URL, params=q, timeout=170)
            r.raise_for_status()
            p = r.json()["properties"]["parameter"]
            df = pd.DataFrame(p); df.index.name = "utc"
            df.to_csv(f)
            print("ok", city, year, len(df), flush=True)
            return
        except Exception as e:
            print("retry", city, year, attempt, repr(e)[:120], flush=True); time.sleep(10 * (attempt + 1))
    print("FAILED", city, year, flush=True)

def build():
    parts = []
    for f in sorted(DIR.glob("*.csv")):
        city = f.stem.rsplit("_", 1)[0]
        d = pd.read_csv(f, dtype={"utc": str})
        d["Datetime"] = pd.to_datetime(d.utc, format="%Y%m%d%H") + pd.Timedelta(hours=5, minutes=30)
        d["Datetime"] = d["Datetime"].dt.floor("h")          # 05:30 IST reading -> 05:00 stamp
        d["City"] = city
        parts.append(d.drop(columns="utc"))
    w = pd.concat(parts).replace(-999.0, float("nan"))
    w = w.drop_duplicates(["City", "Datetime"]).sort_values(["City", "Datetime"])
    w[PARAMS] = w[PARAMS].astype("float32")
    w.to_parquet(C.OUT / "weather_hourly.parquet", index=False)
    print("weather rows", len(w), "cities", w.City.nunique(), "missing %", round(100*w[PARAMS].isna().mean().mean(), 3))

if __name__ == "__main__":
    import sys
    if "build" not in sys.argv:
        for city, (lat, lon) in C.CITY_COORDS.items():
            for year in range(2015, 2021):
                fetch(city, lat, lon, year)
    build()
