"""Step 3b: download fire hotspots over India + Pakistan Punjab from NASA FIRMS.

Source : NASA FIRMS, VIIRS S-NPP 375 m standard-processing archive (VIIRS_SNPP_SP), from 2012.
Access : public yearly per-country archive files (India + Pakistan). The FIRMS API with a MAP_KEY
         gives the same data but is much slower for 5.5 years.
Kept   : type 0 (presumed vegetation fire), confidence nominal/high. Industrial / static heat
         sources (type 2) and low-confidence detections are dropped.
Time   : acq_date + acq_time are UTC -> converted to IST, floored to the hour.
Output : data/fires/<start>.csv chunks and data/fires.parquet
"""
import io, time
import pandas as pd
import requests
import config as C

DIR = C.OUT / "fires"; DIR.mkdir(parents=True, exist_ok=True)
COLS = ["latitude", "longitude", "acq_date", "acq_time", "confidence", "frp", "type"]
URL = "https://firms.modaps.eosdis.nasa.gov/data/country/viirs-snpp/{y}/viirs-snpp_{y}_{c}.csv"
COUNTRIES = ["India", "Pakistan"]   # Pakistan Punjab burning also reaches Amritsar / Delhi

def fetch(year, country):
    f = DIR / f"{country}_{year}.csv"
    if f.exists():
        return
    r = requests.get(URL.format(y=year, c=country), timeout=170); r.raise_for_status()
    d = pd.read_csv(io.StringIO(r.text), usecols=COLS)
    d = d[(d["type"] == 0) & (d["confidence"].isin(["n", "h"]))]
    d.to_csv(f, index=False); print("ok", country, year, len(d), flush=True)

def build():
    parts = [pd.read_csv(f) for f in sorted(DIR.glob("*_20*.csv"))]
    d = pd.concat(parts, ignore_index=True)
    t = d["acq_time"].astype(int).astype(str).str.zfill(4)
    d["Datetime"] = (pd.to_datetime(d["acq_date"] + " " + t, format="%Y-%m-%d %H%M")
                     + pd.Timedelta(hours=5, minutes=30)).dt.floor("h")
    d = d.drop_duplicates(["latitude", "longitude", "Datetime"])
    d[["latitude", "longitude", "frp"]] = d[["latitude", "longitude", "frp"]].astype("float32")
    d[["Datetime", "latitude", "longitude", "frp", "confidence"]].to_parquet(C.OUT / "fires.parquet", index=False)
    print("fire detections", len(d), d.Datetime.min(), d.Datetime.max())

if __name__ == "__main__":
    import sys
    if "build" not in sys.argv:
        for year in range(2015, 2021):
            for country in COUNTRIES:
                fetch(year, country)
    build()
