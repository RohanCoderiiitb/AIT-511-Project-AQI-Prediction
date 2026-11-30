"""Build station-sized offline bundles from aligned Phase 4B forecasts."""
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "phase_4_-additional_analysis/B_data_prediction_visualization"))
from common import BASELINES, MODELS, collect_forecasts


def main():
    models = ["LightGBM"] + [m for m in MODELS if m != "LightGBM"] + BASELINES
    hourly = collect_forecasts(MODELS, ["test"])["test"]
    target = hourly.Datetime + pd.Timedelta(days=1)
    if hourly.assign(target=target).duplicated(["StationId", "target"]).any():
        raise ValueError("Duplicate station-hour in forecast archive")
    grouped = hourly.groupby(["StationId", target.dt.date], observed=True)
    daily = grouped[models].mean().loc[grouped.size() == 24]
    cities = hourly.groupby("StationId", observed=True).City.first()
    directory = HERE / "forecasts"
    directory.mkdir(exist_ok=True)
    stations = {}
    for station, frame in daily.groupby(level=0, observed=True):
        stations[station] = str(cities.loc[station])
        values = {str(day): [round(float(v), 1) for v in row]
                  for (_, day), row in frame.iterrows()}
        (directory / f"{station}.js").write_text(
            f"forecastDays[{json.dumps(station)}]=" + json.dumps(values, separators=(",", ":")) + ";\n")
    for path in directory.glob("*.js"):
        if path.stem not in stations:
            path.unlink()
    (HERE / "forecast-index.js").write_text("const forecastArchive=" +
        json.dumps(dict(models=models, stations=stations), separators=(",", ":")) + ";\n")


if __name__ == "__main__":
    main()
