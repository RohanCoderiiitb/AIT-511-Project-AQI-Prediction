"""Plots for the boosting benchmark. Reads results/ only; nothing is retrained.

Run after the model scripts (and compare.py is not needed):   python plots.py
                                                               python plots.py --split test
Saves PNGs to
  results/<Model>/plots/   tuning_settings.png   val MSE against every setting (random search, stage A)
                           tuning_progress.png   val MSE per trial + best so far
                           validation_curves.png train and val MSE vs each setting, one at a time (stage B)
                           learning_curve.png    val MSE (and MAE) vs number of trees, chosen count marked
                           feature_importance.png
  results/plots/           learning_curves_all.png, comparison_<split>.png, efficiency.png,
                           error_by_month_<split>.png, error_by_hour_<split>.png,
                           bias_by_level_<split>.png, pred_vs_actual_<split>.png,
                           timeseries_<split>.png, error_by_station_history_<split>.png (+ .csv)
"""
import argparse
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent.parent
RESULTS = HERE / "results"
OUT = RESULTS / "plots"
FEATURES_FILE = Path(os.environ.get(
    "FEATURES_FILE", PROJECT / "phase 2 - preprocessing" / "data" / "features.parquet"))
BASELINES_FILE = PROJECT / "phase 2 - preprocessing" / "tables" / "baselines.csv"
WARN = 90.0

# ---- colours: fixed order per model (validated categorical palette, light mode) -----------------
MODELS = ["AdaBoost", "HistGradientBoosting", "XGBoost", "LightGBM", "CatBoost"]
COLOR = dict(zip(MODELS, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]))
BASE = "#8a8984"          # baselines (persistence / climatology) are always neutral grey
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e6e5e0", "#fcfcfb"
SEQ = LinearSegmentedColormap.from_list("blue", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "axes.titlecolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.axisbelow": True, "font.size": 9, "axes.titlesize": 10, "lines.linewidth": 2, "legend.frameon": False,
})


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  saved", path.relative_to(HERE))


def models_run():
    return [m for m in MODELS if (RESULTS / m / "metrics.csv").exists()]


def short(m):
    return "HistGB" if m == "HistGradientBoosting" else m


# =========================================================================== 1. tuning
MSE_UNIT = "(µg/m³)²"
NOT_SETTINGS = ("trial", "val_MSE", "val_MAE", "train_MSE", "seconds")


def _fmt(v):
    if pd.isna(v):
        return "None"
    if isinstance(v, (int, float, np.number)) and float(v).is_integer():
        return str(int(v))
    return str(v)


def plot_tuning(model):
    f = RESULTS / model / "tuning_trials.csv"
    if not f.exists():
        return
    t = pd.read_csv(f).sort_values("trial")
    score = "val_MSE" if "val_MSE" in t else "val_MAE"          # old runs were scored by MAE
    ylab = f"val MSE {MSE_UNIT}" if score == "val_MSE" else "val MAE (µg/m³)"
    best = t.loc[t[score].idxmin()]
    params = [c for c in t.columns if c not in NOT_SETTINGS]

    # (a) val error against every setting: which settings matter, which don't
    n = len(params)
    cols = 3
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(11, 3.1 * rows), squeeze=False)
    for ax, p in zip(axes.flat, params):
        x = t[p]
        categorical = x.dtype == object or x.nunique(dropna=False) <= 4
        if categorical:
            labels = x.map(_fmt)
            cats = sorted(labels.unique(), key=lambda v: (len(v), v))
            pos = labels.map({c: i for i, c in enumerate(cats)}).astype(float)
            jitter = np.random.default_rng(0).uniform(-0.12, 0.12, len(pos))
            xj = pos + jitter
            ax.scatter(xj, t[score], s=36, color=COLOR[model], edgecolor=SURFACE, lw=1)
            ax.scatter([xj.loc[best.name]], [best[score]], s=110, facecolor="none", edgecolor=INK, lw=1.5)
            ax.set_xticks(range(len(cats)), cats)
        else:
            x = x.astype(float)
            ax.scatter(x, t[score], s=36, color=COLOR[model], edgecolor=SURFACE, lw=1)
            ax.scatter([best[p]], [best[score]], s=110, facecolor="none", edgecolor=INK, lw=1.5)
            if x.min() > 0 and x.max() / x.min() >= 20:
                ax.set_xscale("log")
                ax.xaxis.set_minor_formatter(plt.NullFormatter())
        ax.set_title(p)
        ax.set_ylabel(ylab)
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    fig.suptitle(f"{model}: random search (stage A), {ylab.split(' (')[0]} of each trial by setting "
                 "(ringed = best trial)\nAll settings change at once here; see validation_curves.png "
                 "for the effect of each setting on its own", x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    save(fig, RESULTS / model / "plots" / "tuning_settings.png")

    # (b) progress: did more trials keep helping?
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    ax.scatter(t["trial"], t[score], s=30, color=COLOR[model], alpha=0.55, edgecolor="none", label="trial")
    ax.step(t["trial"], t[score].cummin(), where="post", color=COLOR[model], label="best so far")
    ax.set_xlabel("trial")
    ax.set_ylabel(ylab)
    ax.set_title(f"{model}: random search progress", loc="left")
    ax.legend()
    save(fig, RESULTS / model / "plots" / "tuning_progress.png")


def plot_validation_curves(model):
    """Stage B of tuning: train and val MSE as ONE setting changes, the others held at their best."""
    f = RESULTS / model / "validation_curves.csv"
    if not f.exists():
        return
    c = pd.read_csv(f, keep_default_na=False, na_values=[""])
    settings = list(dict.fromkeys(c["setting"]))
    cols = 3
    rows = int(np.ceil(len(settings) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(11, 3.2 * rows), squeeze=False)
    for ax, name in zip(axes.flat, settings):
        d = c[c["setting"] == name].copy()
        numeric = d["value_num"].notna().all() and d["value"].astype(str).ne("None").all()
        if numeric:
            d = d.sort_values("value_num")
            x = d["value_num"].astype(float)
            if x.min() > 0 and x.max() / x.min() >= 20:
                ax.set_xscale("log")
                ax.xaxis.set_minor_formatter(plt.NullFormatter())
        else:
            # numbers in order with None (= no limit) last; text values (e.g. loss) alphabetically
            d = (d.sort_values("value_num", na_position="last") if d["value_num"].notna().any()
                 else d.sort_values("value"))
            x = np.arange(len(d))
            ax.set_xticks(x, d["value"].astype(str))
        ax.plot(x, d["train_MSE"], color=INK2, ls="--", marker="o", ms=3, lw=1.2, label="train MSE")
        ax.plot(x, d["val_MSE"], color=COLOR[model], marker="o", ms=4, label="val MSE")
        ch = np.asarray(d["chosen"].astype(bool))
        ax.scatter(np.asarray(x)[ch], d.loc[ch, "val_MSE"], s=120, facecolor="none", edgecolor=INK, lw=1.5,
                   zorder=5, label="chosen")
        ax.set_title(name)
        ax.set_ylabel(f"MSE {MSE_UNIT}")
    for ax in axes.flat[len(settings):]:
        ax.set_visible(False)
    axes.flat[0].legend(fontsize=8)
    fig.suptitle(f"{model}: validation curves (tuning stage B). Each panel changes one setting, the others "
                 "stay at their best;\ntree count picked from the val curve for every point. Gap between "
                 "the lines = overfitting; val minimum = chosen value", x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    save(fig, RESULTS / model / "plots" / "validation_curves.png")


# =========================================================================== 2. learning curves
def read_curve(model):
    f = RESULTS / model / "learning_curve.csv"
    return pd.read_csv(f) if f.exists() else None


def plot_learning_curves(models):
    curves = {m: read_curve(m) for m in models}
    curves = {m: c for m, c in curves.items() if c is not None}
    if not curves:
        print("  no learning_curve.csv found (re-run the model scripts to create them)")
        return
    for m, c in curves.items():
        log_units = bool(c["log_units"].iloc[0])
        if "val_MSE" not in c:                                   # old run: MAE only
            c["val_MSE"] = np.nan
        n_best = int(c.loc[c["chosen"], "trees"].iloc[0])
        has_mse = c["val_MSE"].notna().all()
        panels = ([("val_MSE", "val MSE" + (" (log units²)" if log_units else f" {MSE_UNIT}"))] if has_mse else []) + \
                 [("val_MAE", "val MAE" + (" (log units)" if log_units else " (µg/m³)"))]
        fig, axes = plt.subplots(1, len(panels), figsize=(6.2 * len(panels), 3.4), squeeze=False)
        for ax, (col, label) in zip(axes.flat, panels):
            ax.plot(c["trees"], c[col], color=COLOR[m])
            ax.axvline(n_best, color=INK, lw=1.2, ls="--")
            ax.annotate(f"chosen: {n_best} trees", (n_best, c[col].min()), xytext=(6, 22),
                        textcoords="offset points", color=INK)
            if "lowest" in c and c["lowest"].any():
                n_low = int(c.loc[c["lowest"], "trees"].iloc[0])
                if n_low != n_best:
                    ax.axvline(n_low, color=BASE, lw=1, ls=":")
                    ax.annotate(f"lowest val MSE: {n_low}", (n_low, c[col].min()), xytext=(6, 8),
                                textcoords="offset points", color=INK2)
            if col == "val_MSE" and "tolerance" in c:
                tol = float(c["tolerance"].iloc[0])
                ax.axhspan(c[col].min(), c[col].min() * (1 + tol), color=COLOR[m], alpha=0.15, lw=0,
                           label=f"within {tol:.1%} of the lowest")
                ax.legend(loc="upper right")
            ax.set_xlabel("number of trees")
            ax.set_ylabel(label)
            lo, hi = c[col].min(), c[col].quantile(0.98)
            ax.set_ylim(lo - 0.05 * (hi - lo), hi)
        rule = "fewest trees within the band" if has_mse else "lowest val MAE"
        fig.suptitle(f"{m}: validation error as trees are added (2015-18 model, scored on 2019). "
                     f"Chosen = {rule}", x=0.01, ha="left", fontsize=10)
        fig.tight_layout()
        save(fig, RESULTS / m / "plots" / "learning_curve.png")

    col = "val_MSE" if all("val_MSE" in c and c["val_MSE"].notna().all() for c in curves.values()) else "val_MAE"
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    for m, c in curves.items():
        ax.plot(c["trees"], c[col], color=COLOR[m], label=short(m))
        n_best = int(c.loc[c["chosen"], "trees"].iloc[0])
        ax.scatter([n_best], c.loc[c["chosen"], col], s=40, color=COLOR[m], edgecolor=INK, zorder=5)
    lo = min(c[col].min() for c in curves.values())
    hi = max(c[col].quantile(0.9) for c in curves.values())
    ax.set_ylim(lo - 0.05 * (hi - lo), hi)
    ax.set_xlabel("number of trees")
    ax.set_ylabel(f"val MSE {MSE_UNIT}" if col == "val_MSE" else "val MAE (µg/m³)")
    ax.set_title("Validation error vs number of trees (dots = chosen tree count)", loc="left")
    ax.legend(loc="upper right")
    save(fig, OUT / "learning_curves_all.png")


# =========================================================================== 3. comparison
def load_table():
    bench = pd.read_csv(RESULTS / "benchmark.csv")
    base = pd.read_csv(BASELINES_FILE) if BASELINES_FILE.exists() else pd.DataFrame()
    return bench, base


def plot_comparison(models, split):
    bench, base = load_table()
    b = bench[bench["split"] == split].set_index("model").reindex(models).dropna(how="all")
    pers = base[(base["split"] == split) & (base["baseline"] == "persistence")] if len(base) else pd.DataFrame()
    panels = [("MAE", "MAE (µg/m³), lower is better"), ("RMSE", "RMSE (µg/m³), lower is better"),
              ("MAE_top10pct", "MAE on worst 10% hours, lower is better"), ("R2", "R², higher is better"),
              ("skill_vs_persistence", "skill vs persistence, higher is better"),
              ("warn_F1", "warning F1 (> 90), higher is better")]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.2))
    x = np.arange(len(b))
    for ax, (col, title) in zip(axes.flat, panels):
        vals = b[col].values
        bars = ax.bar(x, vals, color=[COLOR[m] for m in b.index], width=0.62, edgecolor=SURFACE, lw=2)
        for r, v in zip(bars, vals):
            ax.annotate(f"{v:.3g}", (r.get_x() + r.get_width() / 2, v), xytext=(0, 3),
                        textcoords="offset points", ha="center", color=INK, fontsize=8)
        if len(pers) and col in pers and pd.notna(pers[col].iloc[0]) and col != "skill_vs_persistence":
            pv = pers[col].iloc[0]
            ax.axhline(pv, color=BASE, ls="--", lw=1.5)
            ax.annotate(f"persistence {pv:.3g}", (-0.45, pv), xytext=(0, 3), textcoords="offset points",
                        ha="left", va="bottom", color=INK2, fontsize=8,
                        bbox=dict(boxstyle="square,pad=0.15", fc=SURFACE, ec="none"), zorder=5)
        ax.set_xticks(x, [short(m) for m in b.index], rotation=0)
        ax.set_title(title, loc="left")
        ax.grid(axis="x", visible=False)
        top = max(np.nanmax(vals), pers[col].iloc[0] if len(pers) and col in pers and pd.notna(pers[col].iloc[0]) else 0)
        ax.set_ylim(min(0, np.nanmin(vals)) * 1.15, top * 1.22)
    fig.suptitle(f"Boosting models on {split} (dashed grey = persistence baseline: 'tomorrow = now')",
                 x=0.01, ha="left")
    fig.tight_layout()
    save(fig, OUT / f"comparison_{split}.png")


def plot_efficiency(models):
    bench, _ = load_table()
    v = bench[bench["split"] == "val"].set_index("model").reindex(models).dropna(how="all")
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, (col, label, log) in zip(axes, [("train_seconds", "training time (s, log scale)", True),
                                             ("predict_ms_per_1k_rows", "prediction time per 1,000 rows (ms)", False),
                                             ("model_size_MB", "model size on disk (MB)", False)]):
        for m, r in v.iterrows():
            ax.scatter(r[col], r["MAE"], s=70, color=COLOR[m], edgecolor=SURFACE, lw=2, zorder=3)
            ax.annotate(short(m), (r[col], r["MAE"]), xytext=(6, 4), textcoords="offset points", color=INK2)
        if log:
            ax.set_xscale("log")
        ax.set_xlabel(label)
        ax.set_ylabel("val MAE (µg/m³)")
    axes[0].set_title("Accuracy vs cost: lower-left is better", loc="left")
    fig.tight_layout()
    save(fig, OUT / "efficiency.png")


# =========================================================================== 4. predictions
def load_predictions(models, split):
    preds = {}
    for m in models:
        f = RESULTS / m / f"predictions_{split}.parquet"
        if f.exists():
            p = pd.read_parquet(f)
            p["Datetime"] = pd.to_datetime(p["Datetime"])
            preds[m] = p
    return preds


def best_model(preds):
    return min(preds, key=lambda m: np.mean(np.abs(preds[m]["pred"] - preds[m]["y"])))


def plot_error_by(preds, split, key, xlabel, fname, xticks=None):
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    any_p = next(iter(preds.values()))
    g = (any_p.assign(k=key(any_p), e=(any_p["persistence"] - any_p["y"]).abs()).groupby("k")["e"].mean())
    ax.plot(g.index, g.values, color=BASE, ls="--", label="persistence")
    for m, p in preds.items():
        g = p.assign(k=key(p), e=(p["pred"] - p["y"]).abs()).groupby("k")["e"].mean()
        ax.plot(g.index, g.values, color=COLOR[m], marker="o", ms=4, label=short(m))
    if xticks is not None:
        ax.set_xticks(*xticks)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("MAE (µg/m³)")
    ax.legend(ncol=3, fontsize=8)
    return fig, ax


def plot_predictions(models, split):
    preds = load_predictions(models, split)
    if not preds:
        return
    months = (list(range(1, 13)), ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"])
    fig, ax = plot_error_by(preds, split, lambda p: p["Datetime"].dt.month, "month of forecast", "", months)
    ax.set_title(f"Where the error comes from in time: MAE by month ({split})", loc="left")
    save(fig, OUT / f"error_by_month_{split}.png")

    fig, ax = plot_error_by(preds, split, lambda p: p["Datetime"].dt.hour, "hour of day (same hour tomorrow)", "")
    ax.set_title(f"MAE by hour of day ({split})", loc="left")
    save(fig, OUT / f"error_by_hour_{split}.png")

    # bias by true pollution level: do models under-predict the dangerous hours?
    edges = [0, 30, 60, 90, 120, 250, np.inf]
    names = ["0-30", "30-60", "60-90", "90-120", "120-250", "250+"]
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    any_p = next(iter(preds.values()))
    lvl = pd.cut(any_p["y"], edges, labels=names, right=False)
    share = lvl.value_counts(normalize=True).reindex(names)
    ax.plot(names, (any_p["persistence"] - any_p["y"]).groupby(lvl, observed=False).mean().values,
            color=BASE, ls="--", label="persistence")
    for m, p in preds.items():
        b = (p["pred"] - p["y"]).groupby(pd.cut(p["y"], edges, labels=names, right=False), observed=False).mean()
        ax.plot(names, b.values, color=COLOR[m], marker="o", ms=4, label=short(m))
    ax.axhline(0, color=INK2, lw=1)
    ax.set_xticks(range(len(names)), [f"{n}\n({s:.0%} of hours)" for n, s in zip(names, share)])
    ax.set_xlabel("actual PM2.5 tomorrow (µg/m³)")
    ax.set_ylabel("mean (forecast - actual), µg/m³")
    ax.set_title(f"Bias by pollution level ({split}): below 0 = forecasts too low", loc="left")
    ax.legend(ncol=3, fontsize=8)
    save(fig, OUT / f"bias_by_level_{split}.png")

    # predicted vs actual for the best model (hexbin: there are hundreds of thousands of points)
    m = best_model(preds)
    p = preds[m]
    lim = float(np.quantile(p["y"], 0.995))
    fig, ax = plt.subplots(figsize=(5.4, 5))
    hb = ax.hexbin(p["y"].clip(upper=lim), p["pred"].clip(upper=lim), gridsize=60, cmap=SEQ,
                   norm=LogNorm(), mincnt=1, linewidths=0)
    ax.plot([0, lim], [0, lim], color=INK, lw=1, label="perfect forecast")
    ax.axvline(WARN, color=INK2, lw=1, ls=":")
    ax.axhline(WARN, color=INK2, lw=1, ls=":")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel("actual PM2.5 tomorrow (µg/m³)")
    ax.set_ylabel("forecast (µg/m³)")
    ax.set_title(f"{m}: forecast vs actual ({split})\ndotted lines = warning threshold 90", loc="left")
    cb = fig.colorbar(hb, ax=ax, label="number of hours (log scale)")
    cb.ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    cb.ax.yaxis.set_minor_formatter(plt.NullFormatter())
    ax.legend(loc="upper left")
    save(fig, OUT / f"pred_vs_actual_{split}.png")

    # one station over its most polluted 45 days: actual vs forecast vs persistence
    st = p.groupby("StationId")["y"].agg(["size", "std"])
    station = st[st["size"] > 24 * 60].sort_values("std").index[-1] if (st["size"] > 24 * 60).any() else st["size"].idxmax()
    s = p[p["StationId"] == station].sort_values("Datetime").set_index("Datetime")
    centre = s["y"].rolling("7D").mean().idxmax()
    w = s.loc[centre - pd.Timedelta(days=22): centre + pd.Timedelta(days=22)]
    target_time = w.index + pd.Timedelta(hours=24)
    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.plot(target_time, w["y"], color=INK, lw=1.2, label="actual")
    ax.plot(target_time, w["persistence"].values, color=BASE, lw=1, label="persistence")
    ax.plot(target_time, w["pred"], color=COLOR[m], lw=1.5, label=f"{short(m)} forecast")
    ax.axhline(WARN, color=INK2, lw=1, ls=":")
    ax.set_ylabel("PM2.5 (µg/m³)")
    ax.set_title(f"{station} ({s['City'].iloc[0]}), most polluted 45 days of {split}: 24-hour-ahead forecasts",
                 loc="left")
    ax.legend(ncol=3)
    save(fig, OUT / f"timeseries_{split}.png")


# =========================================================================== 5. station history
def plot_station_history(models, split):
    """Is the error worse for stations with little or no training history?"""
    if not FEATURES_FILE.exists():
        print("  features.parquet not found; skipping station-history plot")
        return
    preds = load_predictions(models, split)
    if not preds:
        return
    f = pd.read_parquet(FEATURES_FILE, columns=["StationId", "split"])
    hours = f[f["split"] == "train"].groupby("StationId").size()
    m = best_model(preds)
    p = preds[m].copy()
    p["train_hours"] = p["StationId"].map(hours).fillna(0)
    bins = [-1, 0, 8760, 2 * 8760, np.inf]
    names = ["none", "< 1 year", "1-2 years", "2+ years"]
    p["history"] = pd.cut(p["train_hours"], bins, labels=names)
    g = p.groupby("history", observed=False).apply(lambda d: pd.Series({
        "share_of_hours": len(d) / len(p), "stations": d["StationId"].nunique(),
        "model_MAE": np.mean(np.abs(d["pred"] - d["y"])) if len(d) else np.nan,
        "persistence_MAE": np.mean(np.abs(d["persistence"] - d["y"])) if len(d) else np.nan}))
    g["skill"] = 1 - g["model_MAE"] / g["persistence_MAE"]
    OUT.mkdir(parents=True, exist_ok=True)
    g.to_csv(OUT / f"error_by_station_history_{split}.csv")
    print(g.round(3).to_string())

    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    x = np.arange(len(names))
    ax.bar(x - 0.18, g["persistence_MAE"], width=0.34, color=BASE, edgecolor=SURFACE, lw=2, label="persistence")
    ax.bar(x + 0.18, g["model_MAE"], width=0.34, color=COLOR[m], edgecolor=SURFACE, lw=2, label=short(m))
    ax.set_xticks(x, [f"{n}\n{int(s)} stations, {h:.0%} of hours" if pd.notna(s) else n
                      for n, s, h in zip(names, g["stations"], g["share_of_hours"])])
    ax.set_xlabel("how much training data (2015-18) the station had")
    ax.set_ylabel(f"{split} MAE (µg/m³)")
    ax.set_title(f"Error by station history ({split})", loc="left")
    ax.grid(axis="x", visible=False)
    ax.legend()
    save(fig, OUT / f"error_by_station_history_{split}.png")


# =========================================================================== 6. feature importance
def plot_importance(model, top=20):
    f = RESULTS / model / "feature_importance.csv"
    if not f.exists():
        return
    imp = pd.read_csv(f)
    imp["share"] = imp["importance"] / imp["importance"].sum()
    imp = imp.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.5, 0.28 * top + 1))
    ax.barh(imp["feature"], imp["share"], color=COLOR[model], height=0.66, edgecolor=SURFACE, lw=1)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlabel("share of total built-in importance")
    ax.grid(axis="y", visible=False)
    ax.set_title(f"{model}: top {top} features (built-in importance of the final model)", loc="left")
    save(fig, RESULTS / model / "plots" / "feature_importance.png")


def main(splits):
    models = models_run()
    print("models found:", models)
    for m in models:
        plot_tuning(m)
        plot_validation_curves(m)
        plot_importance(m)
    plot_learning_curves(models)
    plot_efficiency(models)
    for split in splits:
        plot_comparison(models, split)
        plot_predictions(models, split)
        plot_station_history(models, split)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test", "both"], default="both")
    a = ap.parse_args()
    main(["val", "test"] if a.split == "both" else [a.split])
