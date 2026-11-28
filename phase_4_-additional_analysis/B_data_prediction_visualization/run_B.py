"""Visualize hourly station PM2.5 and evaluate forecasts issued 24 hours earlier."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import (
    BASELINES, HERE, MODEL_GROUPS, MODELS, WARNING, collect_forecasts,
    read_split, score_forecasts,
)

UNIT = "PM2.5 (µg/m³)"
DAY = pd.Timedelta(days=1)
COLORS = ["#226a99", "#c05922", "#398469", "#835795"]
LABEL = {"HistGradientBoosting": "Hist gradient boosting", "DecisionTree": "Decision tree",
         "RandomForest": "Random forest", "PCA+Ridge": "PCA (95%) + Ridge"}
PERIOD = {"val": "2019 validation", "test": "Jan–Jun 2020 test"}
FIT_PERIOD = {"val": "2015–2018", "test": "2015–2019"}


def save(fig, path, description):
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"{path.name} — {description}")


def plot_data(output):
    train = read_split("train", ["season", "pm25_mean24h", "wx_ws10m"]).reset_index()
    target = train.Datetime + DAY
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    cycle, cities, wind, classes = axes.flat

    hourly = train.groupby(["season", target.dt.hour]).y.mean().unstack()
    for season, values in hourly.iterrows():
        name = ["Winter", "Summer", "Monsoon", "Post-monsoon"][int(season)]
        cycle.plot(values.index, values, color=COLORS[int(season)], label=name)
    cycle.set(title="Seasonal and hourly cycles", xlabel="Target hour (IST)", ylabel=f"Mean {UNIT}",
              xticks=[0, 4, 8, 12, 16, 20, 23])
    cycle.legend(ncol=2, fontsize=8)

    means = train.groupby("City", observed=True).y.mean().sort_values()
    cities.barh(means.index, means, color=COLORS[0])
    cities.set(title="Spatial variation across cities", xlabel=f"Mean {UNIT}")
    cities.tick_params(axis="y", labelsize=8)

    # Group wind at issue time; the band shows the middle half of next-day observations.
    bins = pd.qcut(train.wx_ws10m, 10, duplicates="drop")
    groups = train.groupby(bins, observed=True)
    x = groups.wx_ws10m.median()
    quartiles = groups.y.quantile([0.25, 0.50, 0.75]).unstack()
    wind.fill_between(x, quartiles[0.25], quartiles[0.75], color=COLORS[2], alpha=0.22, label="Middle 50%")
    wind.plot(x, quartiles[0.50], "o-", color=COLORS[2], label="Median")
    wind.set(title="Wind at issue time and next-day pollution", xlabel="10 m wind speed (m/s)",
             ylabel=f"Observed {UNIT} at t + 24 h")
    wind.legend(fontsize=8)

    # Each class has its own cumulative distribution, so rare warning hours are visible.
    warning = train.y > WARNING
    probabilities = np.linspace(0.01, 0.99, 99)
    for positive, color, label in [(False, COLORS[0], "≤ 90"), (True, COLORS[1], "> 90")]:
        values = train.loc[warning == positive, "pm25_mean24h"]
        if len(values):
            classes.plot(values.quantile(probabilities), probabilities * 100, color=color,
                         label=f"Target {label} ({len(values) / len(train):.0%} of hours)")
    classes.set(title="Recent PM2.5 by next-day warning status", xlabel=f"Past 24 h mean {UNIT}",
                ylabel="Cumulative share within class (%)")
    classes.legend(fontsize=8)
    fig.suptitle("PM2.5 patterns in the 2015–18 training period", fontweight="bold")
    save(fig, output / "data_patterns.png",
         "Training-period PM2.5 by season, hour and city, plus its relationship to wind and prior-day pollution.")


def plot_agreement(frames, names, output):
    # Binning by the observation exposes bias on severe hours even when they are rare.
    edges = [0, 30, 60, 90, 120, 250, np.inf]
    rows = (len(names) + 3) // 4
    fig, axes = plt.subplots(rows, 4, figsize=(12, 2.9 * rows), sharex=True, sharey=True,
                             squeeze=False, layout="constrained")
    maximum = 0
    for split, frame in frames.items():
        bins = pd.cut(frame.y, edges, include_lowest=True)
        means = frame.groupby(bins, observed=True)[["y"] + names].mean()
        maximum = max(maximum, means.max().max())
        for ax, model in zip(axes.flat, names):
            style = "o-" if split == "val" else "s--"
            ax.plot(means.y, means[model], style, ms=4, color=COLORS[0 if split == "val" else 1],
                    label=f"{PERIOD[split]} · fit {FIT_PERIOD[split]}")
            ax.set_title(LABEL.get(model, model))
    for ax in list(axes.flat)[:len(names)]:
        ax.plot([0, maximum], [0, maximum], ":", color="0.45", zorder=0)
        ax.set_aspect("equal", adjustable="box")
    for i, ax in enumerate(list(axes.flat)[len(names):], start=len(names)):
        ax.set_visible(False)
        axes.flat[i - 4].tick_params(labelbottom=True)  # The panel above loses its shared x labels otherwise.
    axes.flat[0].legend(fontsize=7)
    fig.supxlabel(f"Mean observed {UNIT}")
    fig.supylabel(f"Mean forecast {UNIT}")
    fig.suptitle("Forecast versus observation by pollution level\n"
                 "Each point is one observed concentration band. The dotted line is perfect agreement.", fontsize=13)
    save(fig, output / "forecast_agreement.png",
         "Mean forecasts versus observations by pollution level for every selected model and baseline.")



def episodes(frame):
    # Only complete 24-hour windows qualify. Pick the highest observed mean in two distinct cities.
    indexed = frame.assign(target_time=frame.Datetime + DAY).set_index("target_time").sort_index()
    peaks = []
    for station, group in indexed.groupby("StationId"):
        rolling = group.y.rolling("24h", min_periods=24).mean().dropna()
        if not rolling.empty:
            peaks.append((rolling.max(), group.City.iloc[0], station, rolling.idxmax()))
    peaks = pd.DataFrame(peaks, columns=["mean", "city", "station", "end"])
    selected = peaks.sort_values(["mean", "station"], ascending=[False, True]).drop_duplicates("city").head(2)
    if selected.empty:
        raise ValueError("No station had 24 consecutive target hours for an episode plot")
    for peak in selected.itertuples(index=False):
        hours = pd.date_range(peak.end - 2 * DAY, peak.end + DAY, freq="h")
        # Reindex to the clock so lines break at missing observations.
        yield peak, indexed.loc[indexed.StationId == peak.station].reindex(hours)


def plot_episodes(frame, split, names, output):
    cases = list(episodes(frame))
    groups = []
    for family in [*MODEL_GROUPS, BASELINES]:
        selected = [name for name in family if name in names]
        groups.extend(selected[i:i + 3] for i in range(0, len(selected), 3))
    fig, axes = plt.subplots(len(groups), len(cases), figsize=(5.3 * len(cases) + 1.2, 2 * len(groups) + 0.8),
                             sharex="col", sharey="col", squeeze=False, layout="constrained")
    for col, (peak, hours) in enumerate(cases):
        for row, models in enumerate(groups):
            ax = axes[row, col]
            ax.axvspan(peak.end - pd.Timedelta(hours=23), peak.end, color="0.92")
            ax.plot(hours.index, hours.y, color="0.2", lw=1.5, label="Observed")
            for i, model in enumerate(models):
                ax.plot(hours.index, hours[model], ["-", "--", "-."][i], color=COLORS[i], lw=1.5,
                        label=LABEL.get(model, model))
            if col == len(cases) - 1:
                ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), frameon=False, fontsize=8)
        axes[0, col].set_title(f"{peak.city} · {peak.station}\n24 h mean {peak.mean:.0f} µg/m³")
        axes[-1, col].xaxis.set_major_locator(mdates.DayLocator())
        axes[-1, col].xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    fig.supylabel(UNIT)
    fig.supxlabel("Target time (IST). Shading marks the 24-hour episode.")
    fig.suptitle(f"Forecasts during sustained pollution episodes · {PERIOD[split]} · fit {FIT_PERIOD[split]}",
                 fontweight="bold")
    save(fig, output / f"episodes_{split}.png",
         f"Observed and forecast PM2.5 around peak 24-hour episodes in {PERIOD[split]} using the {FIT_PERIOD[split]} fits.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sections", choices=["data", "predictions", "data,predictions"], default="data,predictions")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--splits", nargs="+", choices=PERIOD, default=["val", "test"])
    parser.add_argument("--output", type=Path, help="Custom results directory")
    parser.add_argument("--no-train", action="store_true", help="Accepted for compatibility; Phase 4B always uses Phase 3 fits and forecasts")
    args = parser.parse_args()
    models = list(dict.fromkeys(args.models))
    splits = list(dict.fromkeys(args.splits))
    output = args.output or HERE / "results"
    # Keep custom comparisons from overwriting the figures linked in the README.
    if args.output is None and (set(models) != set(MODELS) or set(splits) != set(PERIOD)):
        selection = "-".join(models)
        if len(selection) > 200:
            from hashlib import sha256
            selection = "selection-" + sha256(selection.encode()).hexdigest()[:12]
        output = output / ("-".join(splits) + "_" + selection)
    output.mkdir(exist_ok=True, parents=True)
    if "data" in args.sections:
        plot_data(output)
    if "predictions" in args.sections:
        names = models + BASELINES
        frames = collect_forecasts(models, splits)
        scores = []
        for split, frame in frames.items():
            scores.append(score_forecasts(frame, names, split))
            plot_episodes(frame, split, names, output)
        pd.concat(scores, ignore_index=True).to_csv(output / "metrics.csv", index=False, float_format="%.6f")
        plot_agreement(frames, names, output)
    print(f"Saved analysis to {output}")


if __name__ == "__main__":
    main()
