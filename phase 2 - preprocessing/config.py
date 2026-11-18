"""Shared settings for Phase 2 preprocessing (target: PM2.5 at t+24h, hourly, per station)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
RAW = PROJECT / "data" / "raw"
OUT = ROOT / "data"          # large intermediate files (parquet), not committed
TABLES = ROOT / "tables"
FIGS = ROOT / "figures"
SECRETS = PROJECT / ".secrets"

TARGET = "PM2.5"
HORIZON = 24                 # hours ahead

# Xylene dropped (80% missing). AQI / AQI_Bucket dropped (derived from the target, see leakage audit).
POLLUTANTS = ["PM2.5", "PM10", "NO", "NO2", "NOx", "NH3", "CO", "SO2", "O3", "Benzene", "Toluene"]
DROPPED = ["Xylene", "AQI", "AQI_Bucket"]

# Instrument ceilings seen in Phase 1 (values AT the ceiling are kept and flagged)
CAPS = {"PM2.5": 1000, "PM10": 1000, "SO2": 200}
GAS_CAP = 500

# Flat-run thresholds (hours of identical consecutive readings -> treated as a frozen sensor)
FLAT_RUN_HOURS = {"PM2.5": 6, "PM10": 6}
FLAT_RUN_HOURS_DEFAULT = 12
# Exact zeros treated as "no valid reading" (zeros occur ONLY in these four, Phase 1 / run-length check)
ZERO_AS_MISSING = ["NOx", "CO", "Benzene", "Toluene"]

# Chronological split (inclusive bounds on the forecast time t). 24h gap before val and test.
TRAIN_END = "2018-12-31 23:00"
VAL_START, VAL_END = "2019-01-02 00:00", "2019-12-31 23:00"
TEST_START = "2020-01-02 00:00"

# Approximate city-centre coordinates (decimal degrees), used to match NASA POWER / FIRMS grid cells.
CITY_COORDS = {
    "Ahmedabad": (23.03, 72.58), "Aizawl": (23.73, 92.72), "Amaravati": (16.51, 80.52),
    "Amritsar": (31.63, 74.87), "Bengaluru": (12.97, 77.59), "Bhopal": (23.26, 77.41),
    "Brajrajnagar": (21.82, 83.92), "Chandigarh": (30.73, 76.78), "Chennai": (13.08, 80.27),
    "Coimbatore": (11.02, 76.96), "Delhi": (28.61, 77.21), "Ernakulam": (9.98, 76.28),
    "Gurugram": (28.46, 77.03), "Guwahati": (26.14, 91.74), "Hyderabad": (17.39, 78.49),
    "Jaipur": (26.91, 75.79), "Jorapokhar": (23.70, 86.41), "Kochi": (9.93, 76.27),
    "Kolkata": (22.57, 88.36), "Lucknow": (26.85, 80.95), "Mumbai": (19.08, 72.88),
    "Patna": (25.59, 85.14), "Shillong": (25.58, 91.89), "Talcher": (20.95, 85.23),
    "Thiruvananthapuram": (8.52, 76.94), "Visakhapatnam": (17.69, 83.22),
}

# Festival dates (Hindu festivals follow the lunar calendar, so dates move every year).
FESTIVALS = {
    "diwali":   ["2015-11-11", "2016-10-30", "2017-10-19", "2018-11-07", "2019-10-27", "2020-11-14"],
    "dussehra": ["2015-10-22", "2016-10-11", "2017-09-30", "2018-10-19", "2019-10-08", "2020-10-25"],
    "holi":     ["2015-03-06", "2016-03-24", "2017-03-13", "2018-03-02", "2019-03-21", "2020-03-10"],
}
# Days on which very local extreme PM readings are EXPECTED (firecrackers): exempt from spike removal.
SPIKE_EXEMPT_DAYS = ([d for d in FESTIVALS["diwali"]]
                     + [str((__import__("pandas").Timestamp(d) + __import__("pandas").Timedelta("1D")).date()) for d in FESTIVALS["diwali"]]
                     + [f"{y}-01-01" for y in range(2015, 2021)])
