"""
Phase 1: target-agnostic EDA for the CPCB "Air Quality Data in India (2015-2020)" dataset.

Observe only: nothing is imputed, deleted or clipped here.

Usage:
    python eda_phase1.py --data <folder with station_hour.csv etc.> --out <output folder>

Outputs:
    <out>/figures/*.png      plots
    <out>/tables/*.csv       summary tables
    <out>/eda_summary.md     key numbers in one place
"""
import argparse
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

POLLUTANTS = ["PM2.5", "PM10", "NO", "NO2", "NOx", "NH3", "CO", "SO2", "O3",
              "Benzene", "Toluene", "Xylene"]
# Units as published by CPCB: CO in mg/m3, everything else in ug/m3
UNITS = {p: "ug/m3" for p in POLLUTANTS}
UNITS["CO"] = "mg/m3"
POOR_PM25 = 90.0  # CPCB "Poor" starts above 90 ug/m3 (24-h PM2.5)
AQI_ORDER = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]


def season_of(month):
    # Indian seasons as used by IMD/CPCB studies
    return np.select(
        [np.isin(month, [12, 1, 2]), np.isin(month, [3, 4, 5]),
         np.isin(month, [6, 7, 8, 9])],
        ["Winter", "Summer", "Monsoon"], default="Post-monsoon")


SEASON_ORDER = ["Winter", "Summer", "Monsoon", "Post-monsoon"]


class Report:
    def __init__(self, out):
        self.out = out
        self.fig_dir = os.path.join(out, "figures")
        self.tab_dir = os.path.join(out, "tables")
        os.makedirs(self.fig_dir, exist_ok=True)
        os.makedirs(self.tab_dir, exist_ok=True)
        self.lines = ["# Phase 1 EDA summary", ""]

    def h(self, text):
        self.lines += ["", f"## {text}", ""]
        print(f"\n== {text} ==")

    def p(self, text=""):
        self.lines.append(text)
        print(text)

    def table(self, df, name, show=True, max_rows=40):
        df.to_csv(os.path.join(self.tab_dir, f"{name}.csv"))
        if show:
            self.lines.append(df.head(max_rows).to_markdown())
            self.lines.append("")
            self.lines.append(f"_(full table: tables/{name}.csv)_")

    def fig(self, name):
        path = os.path.join(self.fig_dir, f"{name}.png")
        plt.tight_layout()
        plt.savefig(path, dpi=130)
        plt.close("all")
        self.lines.append(f"![{name}](figures/{name}.png)")
        return path

    def save(self):
        with open(os.path.join(self.out, "eda_summary.md"), "w", encoding="utf-8") as f:
            f.write("\n".join(self.lines) + "\n")


# --------------------------------------------------------------------------- load
def load(data_dir):
    def path(name):
        p = os.path.join(data_dir, name)
        return p if os.path.exists(p) else None

    stations = pd.read_csv(path("stations.csv"), encoding="utf-8-sig")
    sday = pd.read_csv(path("station_day.csv"), parse_dates=["Date"])
    shour = None
    if path("station_hour.csv"):
        cols = pd.read_csv(path("station_hour.csv"), nrows=0).columns
        dtypes = {c: "float32" for c in POLLUTANTS + ["AQI"] if c in cols}
        shour = pd.read_csv(path("station_hour.csv"), dtype=dtypes,
                            parse_dates=["Datetime"])
    return stations, sday, shour


def add_meta(df, stations, tcol):
    df = df.merge(stations[["StationId", "City", "State"]], on="StationId", how="left")
    t = df[tcol]
    df["year"] = t.dt.year
    df["month"] = t.dt.month
    df["season"] = season_of(df["month"].to_numpy())
    return df


# --------------------------------------------------------------------------- 1 inventory
def inventory(R, stations, sday, shour):
    R.h("1. Inventory")
    rows = []
    for name, df, tcol in [("station_day", sday, "Date"), ("station_hour", shour, "Datetime")]:
        if df is None:
            continue
        rows.append({
            "file": name, "rows": len(df), "cols": df.shape[1],
            "stations": df["StationId"].nunique(), "cities": df["City"].nunique(),
            "start": df[tcol].min(), "end": df[tcol].max(),
            "duplicate (station,time)": int(df.duplicated(["StationId", tcol]).sum()),
        })
    R.table(pd.DataFrame(rows).set_index("file"), "inventory")
    R.p()
    R.p(f"stations.csv: {len(stations)} stations, {stations['City'].nunique()} cities, "
        f"{stations['State'].nunique()} states. Status counts: "
        f"{stations['Status'].value_counts(dropna=False).to_dict()}")
    R.p("Units (CPCB): all pollutants in ug/m3 except CO in mg/m3.")

    base = shour if shour is not None else sday
    tcol = "Datetime" if shour is not None else "Date"
    per_station = base.groupby(["StationId", "City"]).agg(
        rows=(tcol, "size"), first=(tcol, "min"), last=(tcol, "max"),
        pm25_available=("PM2.5", lambda s: s.notna().mean())).sort_values("rows", ascending=False)
    R.p()
    R.p("Rows per station (from the finest file available):")
    R.table(per_station, "rows_per_station", max_rows=15)

    per_city = base.groupby("City").agg(stations=("StationId", "nunique"), rows=(tcol, "size")) \
        .sort_values("rows", ascending=False)
    R.p()
    R.table(per_city, "rows_per_city")

    yr = base.groupby("year").agg(rows=(tcol, "size"), stations=("StationId", "nunique"))
    R.p()
    R.table(yr, "rows_per_year")

    # station activity timeline
    m = base.assign(ym=base[tcol].dt.to_period("M")).groupby(["StationId", "ym"])["PM2.5"] \
        .apply(lambda s: s.notna().mean()).unstack()
    order = per_station.reset_index().sort_values("first")["StationId"]
    m = m.reindex(order)
    plt.figure(figsize=(14, max(6, len(m) * 0.12)))
    sns.heatmap(m, cmap="viridis", vmin=0, vmax=1, cbar_kws={"label": "PM2.5 availability"},
                yticklabels=len(m) <= 60)
    xt = np.arange(0, m.shape[1], 6)
    plt.xticks(xt + 0.5, [str(m.columns[i]) for i in xt], rotation=90)
    plt.title("PM2.5 data availability per station per month (stations sorted by start date)")
    R.fig("station_timeline_pm25")


# --------------------------------------------------------------------------- 2 ranges
def ranges(R, df, label):
    R.h(f"2. Value ranges ({label})")
    cols = [c for c in POLLUTANTS + ["AQI"] if c in df.columns]
    d = df[cols].describe(percentiles=[.01, .5, .99, .999]).T
    d["negatives"] = (df[cols] < 0).sum()
    d["zeros"] = (df[cols] == 0).sum()
    d["unit"] = [UNITS.get(c, "index") for c in cols]
    R.table(d.round(2), f"value_ranges_{label}")


# --------------------------------------------------------------------------- 3 missingness
def missingness(R, df, label, tcol):
    R.h(f"3. Missingness ({label})")
    cols = [c for c in POLLUTANTS + ["AQI"] if c in df.columns]
    miss = df[cols].isna()

    overall = miss.mean().sort_values().to_frame("missing_frac")
    R.table(overall.round(3), f"missing_overall_{label}")

    by_year = miss.groupby(df["year"]).mean()
    by_season = miss.groupby(df["season"]).mean().reindex(SEASON_ORDER)
    by_station = miss.groupby(df["StationId"]).mean()
    by_city = miss.groupby(df["City"]).mean()
    R.p()
    R.p("By year:")
    R.table(by_year.round(2), f"missing_by_year_{label}")
    R.p()
    R.p("By season:")
    R.table(by_season.round(2), f"missing_by_season_{label}")
    R.table(by_station.round(3), f"missing_by_station_{label}", show=False)
    R.table(by_city.round(3), f"missing_by_city_{label}", show=False)

    fig, ax = plt.subplots(1, 2, figsize=(16, 6), gridspec_kw={"width_ratios": [1, 2]})
    sns.heatmap(by_year.T, annot=True, fmt=".2f", cmap="Reds", vmin=0, vmax=1, ax=ax[0])
    ax[0].set_title("Missing fraction by year")
    sns.heatmap(by_city.T, cmap="Reds", vmin=0, vmax=1, ax=ax[1])
    ax[1].set_title("Missing fraction by city")
    R.fig(f"missingness_year_city_{label}")

    # Is PM2.5 missingness related to pollution level? Compare PM10 when PM2.5 is missing vs present
    if "PM10" in df.columns:
        pm10_when_missing = df.loc[miss["PM2.5"], "PM10"].median()
        pm10_when_present = df.loc[~miss["PM2.5"], "PM10"].median()
        R.p()
        R.p(f"Non-randomness check: median PM10 when PM2.5 is missing = {pm10_when_missing:.1f}, "
            f"when present = {pm10_when_present:.1f}")

    # Gap lengths for PM2.5 within each station (hours or days)
    gaps = []
    for sid, g in df[["StationId", tcol, "PM2.5"]].sort_values(tcol).groupby("StationId"):
        isna = g["PM2.5"].isna().to_numpy()
        if not isna.any():
            continue
        run_id = np.cumsum(np.r_[True, isna[1:] != isna[:-1]])
        lengths = pd.Series(isna).groupby(run_id).agg(["first", "size"])
        gaps.append(lengths.loc[lengths["first"], "size"])
    if gaps:
        gaps = pd.concat(gaps)
        q = gaps.describe(percentiles=[.5, .9, .99])
        R.p(f"PM2.5 gap length (consecutive missing {label} steps): "
            f"n_gaps={int(q['count'])}, median={q['50%']:.0f}, p90={q['90%']:.0f}, "
            f"p99={q['99%']:.0f}, max={q['max']:.0f}")
        bins = [0, 1, 3, 6, 24, 24 * 7, 24 * 30, np.inf] if label == "hour" else [0, 1, 3, 7, 30, 90, np.inf]
        R.table(pd.cut(gaps, bins).value_counts().sort_index().to_frame("gaps"),
                f"gap_lengths_{label}")


# --------------------------------------------------------------------------- 4 faults
def faults(R, df, label, tcol, flat_len):
    R.h(f"4. Suspicious readings ({label}) - observed, not fixed")
    cols = [c for c in POLLUTANTS if c in df.columns]
    df = df.sort_values(["StationId", tcol])
    rows = []
    for c in cols:
        x = df[c]
        sid = df["StationId"]
        # flat-lines: same non-null value repeated >= flat_len times in a row within a station
        same = (x == x.groupby(sid).shift()) & x.notna()
        run_id = (~same).cumsum()
        run_len = same.groupby(run_id).transform("sum") + 1
        flat_mask = run_len >= flat_len
        # spikes: > 5x the station's rolling median of the surrounding window and > p99.9
        med = x.groupby(sid).transform(lambda s: s.rolling(25 if label == "hour" else 7,
                                                            center=True, min_periods=5).median())
        p999 = x.quantile(0.999)
        spike = (x > 5 * med) & (x > p999)
        rows.append({"pollutant": c, "negatives": int((x < 0).sum()),
                     f"in flat runs >= {flat_len}": int(flat_mask.sum()),
                     "flat frac": round(flat_mask.mean(), 4),
                     "isolated spikes": int(spike.sum()), "p99.9": round(float(p999), 1),
                     "max": round(float(x.max()), 1)})
    t = pd.DataFrame(rows).set_index("pollutant")
    R.table(t, f"faults_{label}")
    R.p("Spikes = value > 5x local rolling median AND above the global 99.9th percentile. "
        "Real episodes (Diwali, stubble burning) rise over several steps, so they mostly don't trigger this.")

    # worst flat-line offenders for PM2.5
    x = df["PM2.5"]
    same = (x == x.groupby(df["StationId"]).shift()) & x.notna()
    run_id = (~same).cumsum()
    run_len = same.groupby(run_id).transform("sum") + 1
    worst = df.loc[run_len >= flat_len].groupby("StationId").size().sort_values(ascending=False).head(10)
    if len(worst):
        R.p()
        R.p("Stations with most PM2.5 values inside flat runs:")
        R.table(worst.to_frame("values_in_flat_runs"), f"flat_pm25_stations_{label}")


# --------------------------------------------------------------------------- 5 patterns
def patterns(R, sday, shour):
    R.h("5. Patterns")
    d = sday
    # distribution
    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    d["PM2.5"].dropna().clip(upper=600).hist(bins=120, ax=ax[0])
    ax[0].set_title("Daily PM2.5 (clipped at 600 for display)")
    ax[0].axvline(POOR_PM25, color="r", ls="--", label="Poor threshold (90)")
    ax[0].legend()
    np.log1p(d["PM2.5"].dropna().clip(lower=0)).hist(bins=120, ax=ax[1])
    ax[1].set_title("log(1 + daily PM2.5)")
    R.fig("pm25_distribution")
    R.p(f"Daily PM2.5 skewness = {d['PM2.5'].skew():.2f} (log1p: "
        f"{np.log1p(d['PM2.5'].clip(lower=0)).skew():.2f})")

    # seasonality: monthly mean by city (top cities by data)
    top = d.groupby("City")["PM2.5"].count().sort_values(ascending=False).head(10).index
    mon = d[d["City"].isin(top)].groupby(["City", "month"])["PM2.5"].mean().unstack(0)
    plt.figure(figsize=(11, 5))
    mon.plot(ax=plt.gca(), marker="o")
    plt.axhline(POOR_PM25, color="r", ls="--", lw=1)
    plt.title("Monthly mean daily PM2.5, top-10 cities by data volume")
    plt.xticks(range(1, 13))
    plt.ylabel("ug/m3")
    R.fig("seasonality_by_city")
    R.table(mon.round(1), "monthly_mean_pm25_by_city", show=False)

    seas = d.groupby("season")[POLLUTANTS].mean().reindex(SEASON_ORDER)
    R.p("Seasonal mean of each pollutant (all stations):")
    R.table(seas.round(1), "seasonal_means")

    # trend over time
    plt.figure(figsize=(13, 4))
    d.set_index("Date")["PM2.5"].resample("W").mean().plot()
    plt.title("Weekly mean PM2.5 across all stations")
    R.fig("pm25_weekly_trend")

    # city boxplot
    order = d.groupby("City")["PM2.5"].median().sort_values(ascending=False).index
    plt.figure(figsize=(14, 5))
    sns.boxplot(data=d, x="City", y="PM2.5", order=order, showfliers=False)
    plt.xticks(rotation=90)
    plt.axhline(POOR_PM25, color="r", ls="--", lw=1)
    plt.title("Daily PM2.5 by city (outliers hidden)")
    R.fig("pm25_by_city_box")

    # day of week
    dow = d.groupby(d["Date"].dt.dayofweek)[["PM2.5", "NO2", "CO"]].mean()
    dow.index = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    R.p("Day-of-week means:")
    R.table(dow.round(2), "day_of_week_means")

    # diurnal (hourly data)
    if shour is not None:
        hr = shour.groupby([shour["season"], shour["Datetime"].dt.hour])[["PM2.5", "NO2", "O3", "CO"]] \
            .mean()
        fig, ax = plt.subplots(1, 4, figsize=(18, 4))
        for a, c in zip(ax, ["PM2.5", "NO2", "O3", "CO"]):
            hr[c].unstack(0)[SEASON_ORDER].plot(ax=a)
            a.set_title(f"Diurnal {c}")
            a.set_xlabel("hour")
        R.fig("diurnal_profiles")
        R.table(hr.round(2), "diurnal_means", show=False)

    # correlations
    corr = d[POLLUTANTS + ["AQI"]].corr(method="spearman")
    plt.figure(figsize=(9, 7))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1)
    plt.title("Spearman correlation (daily)")
    R.fig("correlation_daily")
    R.table(corr.round(2), "correlation_daily", show=False)
    R.p(f"Spearman corr AQI vs PM2.5 = {corr.loc['AQI', 'PM2.5']:.2f}, "
        f"AQI vs PM10 = {corr.loc['AQI', 'PM10']:.2f} (AQI is derived from these, so never a feature).")


# --------------------------------------------------------------------------- 6 autocorrelation
def lag_corr(df, tcol, col, lags, freq):
    """Pearson corr between x_t and x_{t-k} within each station on a regular time grid."""
    out = {}
    pieces = []
    for sid, g in df[["StationId", tcol, col]].groupby("StationId"):
        s = g.set_index(tcol)[col].sort_index()
        s = s[~s.index.duplicated()].asfreq(freq)
        pieces.append(s)
    for k in lags:
        a, b = [], []
        for s in pieces:
            sh = s.shift(k)
            m = s.notna() & sh.notna()
            a.append(s[m].to_numpy())
            b.append(sh[m].to_numpy())
        a, b = np.concatenate(a), np.concatenate(b)
        out[k] = (np.corrcoef(a, b)[0, 1], np.corrcoef(np.log1p(np.clip(a, 0, None)),
                                                       np.log1p(np.clip(b, 0, None)))[0, 1], len(a))
    return pd.DataFrame(out, index=["corr", "corr_log", "pairs"]).T


def autocorr(R, sday, shour):
    R.h("6. Autocorrelation (how predictable is the future from the past?)")
    for col in ["PM2.5", "AQI"]:
        t = lag_corr(sday, "Date", col, [1, 2, 3, 7, 14, 30, 365], "D")
        R.p(f"Daily {col}, lag in days:")
        R.table(t.round(3), f"autocorr_daily_{col}")
        R.p()
    if shour is not None:
        t = lag_corr(shour, "Datetime", "PM2.5", [1, 2, 3, 6, 12, 24, 48, 168], "h")
        R.p("Hourly PM2.5, lag in hours:")
        R.table(t.round(3), "autocorr_hourly_PM2.5")
        plt.figure(figsize=(8, 4))
        plt.plot(t.index, t["corr"], marker="o")
        plt.xscale("log")
        plt.xticks(t.index, t.index)
        plt.xlabel("lag (hours)")
        plt.ylabel("corr")
        plt.title("Hourly PM2.5 autocorrelation (within station)")
        R.fig("autocorr_hourly")


# --------------------------------------------------------------------------- 7 class balance
def class_balance(R, sday):
    R.h("7. Class balance (unhealthy days)")
    d = sday.dropna(subset=["PM2.5"])
    poor = d["PM2.5"] > POOR_PM25
    R.p(f"Station-days with PM2.5 > {POOR_PM25:.0f} (Poor or worse): {poor.mean():.1%} "
        f"of {len(d):,} non-missing station-days")
    R.table(poor.groupby(d["season"]).mean().reindex(SEASON_ORDER).to_frame("poor_frac").round(3),
            "poor_frac_by_season")
    R.p()
    by_city = poor.groupby(d["City"]).agg(["mean", "size"]).rename(
        columns={"mean": "poor_frac", "size": "days"}).sort_values("poor_frac", ascending=False)
    R.table(by_city.round(3), "poor_frac_by_city")

    if "AQI_Bucket" in sday.columns:
        b = sday["AQI_Bucket"].value_counts(dropna=False)
        b = b.reindex(AQI_ORDER + [x for x in b.index if x not in AQI_ORDER])
        R.p()
        R.p("AQI_Bucket distribution (station_day):")
        R.table((b / b.sum()).round(3).to_frame("frac").assign(count=b), "aqi_bucket_dist")
        plt.figure(figsize=(8, 4))
        b.drop([x for x in b.index if pd.isna(x)], errors="ignore").plot.bar()
        plt.title("AQI_Bucket counts (station-days)")
        R.fig("aqi_bucket_counts")

    # extremes
    q = d["PM2.5"].quantile([.9, .95, .99])
    R.p(f"PM2.5 top percentiles (daily): p90={q[.9]:.0f}, p95={q[.95]:.0f}, p99={q[.99]:.0f}")


# --------------------------------------------------------------------------- 8 target candidates
def target_candidates(R, sday, shour):
    R.h("8. Target candidates: PM2.5 vs AQI")
    rows = []
    for name, df in [("station_day", sday), ("station_hour", shour)]:
        if df is None:
            continue
        for c in ["PM2.5", "PM10", "AQI"]:
            rows.append({"file": name, "target": c, "non_missing_rows": int(df[c].notna().sum()),
                         "frac": round(df[c].notna().mean(), 3),
                         "stations_with_>50%": int((df.groupby("StationId")[c]
                                                    .apply(lambda s: s.notna().mean()) > .5).sum())})
    R.table(pd.DataFrame(rows).set_index(["file", "target"]), "target_candidates")
    R.p("Rule of thumb: the target needs >= 100k non-missing rows after dropping rows "
        "where the label is missing.")


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="eda_out")
    ap.add_argument("--skip-hourly", action="store_true")
    args = ap.parse_args()
    t0 = time.time()

    R = Report(args.out)
    stations, sday, shour = load(args.data)
    if args.skip_hourly:
        shour = None
    sday = add_meta(sday, stations, "Date")
    if shour is not None:
        shour = add_meta(shour, stations, "Datetime")
    print(f"loaded in {time.time() - t0:.0f}s")

    inventory(R, stations, sday, shour)
    ranges(R, sday, "day")
    if shour is not None:
        ranges(R, shour, "hour")
    missingness(R, sday, "day", "Date")
    if shour is not None:
        missingness(R, shour, "hour", "Datetime")
    faults(R, sday, "day", "Date", flat_len=5)
    if shour is not None:
        faults(R, shour, "hour", "Datetime", flat_len=12)
    patterns(R, sday, shour)
    autocorr(R, sday, shour)
    class_balance(R, sday)
    target_candidates(R, sday, shour)

    R.save()
    print(f"\ndone in {time.time() - t0:.0f}s -> {args.out}")


if __name__ == "__main__":
    main()
