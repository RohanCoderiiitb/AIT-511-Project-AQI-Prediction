"""Experiment D: Robustness & Sensitivity Analysis.

Every Phase 3 model is rebuilt with its SAVED tuned settings (never re-tuned) and stressed in two ways:

A. Test-time stresses (models trained once on 2015-18, inputs of the 2019 validation year corrupted):
   noise    multiplicative sensor noise on pollutant readings; additive noise on weather
   faults   sensor spikes (x3-x6) and frozen sensors in the current PM2.5 reading
   missing  station outages: short gaps (forward-filled, as in phase 2) or long gaps (seasonal median),
            missing completely at random or concentrated in the most polluted hours (MNAR)
   groups   each feature group perturbed on its own (noise or permutation) -> which inputs matter
   elastic  +Δ on one physical input (wind, humidity, temperature, rain, fires, PM2.5) -> direction and
            size of the forecast's response, checked against the expected physical sign
B. Training-data stresses (models retrained on reduced or shifted data):
   years    fewer / different training years (2018 only ... 2015-18; 2015-17 = no recent year)
   stations train on 25/50/75% of the stations; score seen vs unseen stations
   size     fewer training rows
   seeds    different random seeds (training randomness)
C. Distribution shift:
   time     reference model on 2019, 2020 before the lockdown, 2020 lockdown (from 25 Mar);
            adversarial validation (can a classifier tell the periods apart?) and PSI per feature
   space    leave-one-city-out for the largest cities; North -> South and South -> North
Finally a robustness scorecard (% change in MAE under a standard level of each stress) and
results/D_summary.md with the key numbers.

All retraining uses the same row cap as the reference (default 200k rows, stratified by station x month),
so every comparison is like for like. Results are saved after every model, so the run can be stopped and
resumed; finished (section, condition, model) entries are skipped.

Run (from this folder):   python run_D.py
                          python run_D.py --sections noise missing years --models LightGBM XGBoost
Outputs: results/figures/*.png, results/tables/*.csv, results/D_summary.md, results/models/
"""
import argparse
import json
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

plt = C.setup_plots()
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

OUT = C.HERE / "results"
FIG, TAB, MOD = OUT / "figures", OUT / "tables", OUT / "models"
DIV = LinearSegmentedColormap.from_list("div", ["#1c5cab", "#86b6ef", "#f1f0ec", "#f2a37a", "#c2410c"])  # blue = better
SEQ = LinearSegmentedColormap.from_list("blue", ["#eaf2fd", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
ALL_SECTIONS = ["noise", "faults", "missing", "groups", "elastic", "years", "stations", "size", "seeds",
                "time", "space"]
LOCKDOWN = pd.Timestamp("2020-03-25")
NORTH_LAT = 23.5
POLLUTANTS = ["PM2.5", "PM10", "NO", "NO2", "NOx", "NH3", "CO", "SO2", "O3", "Benzene", "Toluene"]


# =========================================================================== bookkeeping
class Recorder:
    """Rows of one results table, saved after every add; .done() lets a rerun skip finished work."""

    def __init__(self, name):
        self.path = TAB / f"{name}.csv"
        self.df = pd.read_csv(self.path) if self.path.exists() else pd.DataFrame()

    def done(self, **key):
        if self.df.empty:
            return False
        m = np.ones(len(self.df), bool)
        for k, v in key.items():
            if k not in self.df:
                return False
            m &= self.df[k].astype(str).to_numpy() == str(v)
        return bool(m.any())

    def add(self, row):
        self.df = pd.concat([self.df, pd.DataFrame([row])], ignore_index=True)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.df.to_csv(self.path, index=False)


def score(model_name, y, pred, pers):
    m = C.regression_metrics(y, pred, pers)
    return {k: m[k] for k in ("rows", "MAE", "RMSE", "R2", "bias", "MAE_top10pct", "skill_vs_persistence",
                              "warn_precision", "warn_recall", "warn_F1", "PR_AUC")}


# =========================================================================== context
class Ctx:
    def __init__(self, a):
        self.a = a
        self.features = C.feature_names()
        self.groups = C.feature_groups()
        print("[D] loading the phase 2 feature table")
        self.parts = C.load_parts()
        self.models = C.available_models(a.models)
        self.eval = C.stratified_sample(self.parts["val"], a.eval_rows, seed=7)    # for test-time stresses
        self.train_std = self.parts["train"][self.features].std()
        self._ref = {}

    def ref(self, m):
        """Reference model: trained on 2015-18 with the row cap (cached on disk)."""
        if m not in self._ref:
            self._ref[m] = C.cached_forecaster(MOD / f"ref_{m.replace('+', '_')}.joblib", m, self.parts["train"],
                                               self.features, row_cap=self.a.row_cap, n_jobs=self.a.n_jobs,
                                               use_gpu=self.a.use_gpu)[0]
        return self._ref[m]

    def retrain(self, m, train_df, tag, seed=C.SEED):
        path = MOD / tag / f"{m.replace('+', '_')}.joblib"
        f, info = C.cached_forecaster(path, m, train_df, self.features, row_cap=self.a.row_cap, seed=seed,
                                      sample_seed=seed, n_jobs=self.a.n_jobs, use_gpu=self.a.use_gpu)
        if not self.a.keep_models:                        # retrained models can be large (RF); keep only the json
            path.unlink(missing_ok=True)
        return f, info


# =========================================================================== perturbations (test time)
def cols_like(df, prefix_list):
    return [c for c in df.columns if any(c.startswith(p) for p in prefix_list)]


PM_LAG = [f"pm25_lag{k}" for k in (0, 1, 2, 3, 6, 12, 24, 48, 72, 168)]
PM_MEAN = {"pm25_mean6h": 6, "pm25_mean24h": 24, "pm25_mean72h": 72, "pm25_mean168h": 168}
PM_SINGLE = ["pm25_std24h", "pm25_max24h", "pm25_min24h"]
OTHER_SINGLE = [f"{p.lower()}_now" for p in POLLUTANTS[1:]] + ["pm10_lag24", "no2_lag24", "co_lag24"]
OTHER_MEAN = ["pm10_mean24h", "no2_mean24h", "co_mean24h", "so2_mean24h", "o3_mean24h"]
WEATHER = ["wx_t2m", "wx_rh2m", "wx_qv2m", "wx_t2mdew", "wx_ws2m", "wx_ws10m", "wx_wd_sin", "wx_wd_cos",
           "wx_prectotcorr", "wx_ps", "wx_allsky_sfc_sw_dwn", "wx_cloud_amt", "wx_rain_24h", "wx_ws10_mean24h",
           "wx_rh_mean24h", "wx_t2m_change24h", "wx_ps_change24h"]


def recompute_diffs(X):
    for k in (1, 3, 24):
        X[f"pm25_diff{k}h"] = X["pm25_lag0"] - X[f"pm25_lag{k}"]


def pollutant_noise(X, sigma, rng):
    """Independent multiplicative noise per reading: sd = sigma for a single reading, sigma/sqrt(w) for a
    w-hour mean (averaging cancels independent noise). Differences are recomputed from the noisy lags."""
    X = X.copy()
    for c in PM_LAG + PM_SINGLE + OTHER_SINGLE:
        if c in X:
            X[c] = np.clip(X[c] * (1 + sigma * rng.standard_normal(len(X))), 0, None)
    for c, w in {**PM_MEAN, **{c: 24 for c in OTHER_MEAN}}.items():
        if c in X:
            X[c] = np.clip(X[c] * (1 + sigma / np.sqrt(w) * rng.standard_normal(len(X))), 0, None)
    recompute_diffs(X)
    return X


def weather_noise(X, sigma, rng, std):
    """Additive noise of sigma x (train standard deviation) on every weather input."""
    X = X.copy()
    for c in WEATHER:
        if c in X:
            X[c] = X[c] + sigma * std[c] * rng.standard_normal(len(X))
    for c in ("wx_rh2m", "wx_rh_mean24h"):
        if c in X:
            X[c] = X[c].clip(0, 100)
    for c in ("wx_ws2m", "wx_ws10m", "wx_ws10_mean24h", "wx_prectotcorr", "wx_rain_24h", "wx_allsky_sfc_sw_dwn"):
        if c in X:
            X[c] = X[c].clip(lower=0)
    return X


def spikes(X, frac, rng):
    """A fraction of rows get a x3-x6 spike in the current PM2.5 reading (capped at the 1000 ceiling);
    every feature that contains that reading is updated consistently."""
    X = X.copy()
    idx = rng.random(len(X)) < frac
    old = X.loc[idx, "pm25_lag0"].to_numpy()
    new = np.minimum(old * rng.uniform(3, 6, idx.sum()), 1000)
    X.loc[idx, "pm25_lag0"] = new
    for c, w in PM_MEAN.items():
        X.loc[idx, c] = X.loc[idx, c] + (new - old) / w
    X.loc[idx, "pm25_max24h"] = np.maximum(X.loc[idx, "pm25_max24h"], new)
    recompute_diffs(X)
    return X


def frozen(X, frac, rng):
    """A fraction of rows come from a sensor stuck for the last 6 hours (lags 0-3 repeat lag 6)."""
    X = X.copy()
    idx = rng.random(len(X)) < frac
    v = X.loc[idx, "pm25_lag6"].to_numpy()
    old = X.loc[idx, ["pm25_lag0", "pm25_lag1", "pm25_lag2", "pm25_lag3"]].sum(axis=1).to_numpy()
    for k in (0, 1, 2, 3):
        X.loc[idx, f"pm25_lag{k}"] = v
    X.loc[idx, "pm25_mean6h"] = X.loc[idx, "pm25_mean6h"] + (4 * v - old) / 6
    recompute_diffs(X)
    return X


class SeasonalMedian:
    """Phase 2 imputation fallback: train-period median for station x month x hour (-> month x hour -> global),
    computed only where the reading was really measured (miss flag = 0)."""

    def __init__(self, train):
        self.tabs = {}
        t = train.assign(month=train.Datetime.dt.month, hour=train.Datetime.dt.hour)
        spec = {"PM2.5": ("pm25_lag0", "miss_PM2.5")}
        spec.update({p: (f"{p.lower()}_now", f"miss_{p}") for p in POLLUTANTS[1:]})
        for p, (col, flag) in spec.items():
            if col not in t or flag not in t:
                continue
            ok = t[t[flag] == 0]
            self.tabs[col] = (ok.groupby(["StationId", "month", "hour"])[col].median(),
                              ok.groupby(["month", "hour"])[col].median(), ok[col].median())
        self.spec = spec

    def values(self, col, ids, dt, hour_offset=0):
        st, mh, glob = self.tabs[col]
        t = dt - pd.Timedelta(hours=hour_offset)
        key = pd.MultiIndex.from_arrays([ids, t.dt.month, t.dt.hour])
        v = st.reindex(key).to_numpy(dtype=np.float64, copy=True)
        miss = np.isnan(v)
        if miss.any():
            v[miss] = mh.reindex(pd.MultiIndex.from_arrays([t.dt.month[miss], t.dt.hour[miss]])).to_numpy()
        return np.where(np.isnan(v), glob, v)


def outages(X, meta, rate, mode, rng, sm):
    """Station outages at the forecast time t (all sensors of the station lost together).

    short : 1-3 h gap. Phase 2 forward-fills <= 3 h, so the current values become the previous hour's
            (pm25_lag0 <- pm25_lag1); missing flags set to 1.
    long  : >= 4 h gap. Forward fill is exhausted, so readings at t, t-1, t-2, t-3 h become seasonal medians;
            rolling means are updated for the replaced hours; flags set to 1.
    MNAR  : the outage probability rises with the current PM2.5 level (sensors fail in extreme episodes),
            scaled so that the average rate is still `rate`.
    """
    X = X.copy()
    n = len(X)
    if mode.endswith("MNAR"):
        r = X["pm25_lag0"].rank(pct=True).to_numpy()
        p = rate * (0.1 + 1.8 * r)
        p = np.clip(p * rate / max(p.mean(), 1e-9), 0, 1)
    else:
        p = np.full(n, rate)
    idx = rng.random(n) < p
    if not idx.any():
        return X
    ids, dt = meta["StationId"].to_numpy()[idx], meta["Datetime"][idx]
    for pol in POLLUTANTS:
        if f"miss_{pol}" in X:
            X.loc[idx, f"miss_{pol}"] = 1.0
    if mode.startswith("short"):
        X.loc[idx, "pm25_lag0"] = X.loc[idx, "pm25_lag1"]
    else:
        old = X.loc[idx, [f"pm25_lag{k}" for k in range(4)]].sum(axis=1).to_numpy()
        new = np.zeros(idx.sum())
        for k in range(4):
            v = sm.values("pm25_lag0", ids, dt, hour_offset=k)
            X.loc[idx, f"pm25_lag{k}"] = v
            new += v
        for c, w in (("pm25_mean6h", 6), ("pm25_mean24h", 24), ("pm25_mean72h", 72), ("pm25_mean168h", 168)):
            X.loc[idx, c] = np.clip(X.loc[idx, c] + (new - old) / w, 0, None)
        for pol in POLLUTANTS[1:]:
            col = f"{pol.lower()}_now"
            if col in sm.tabs:
                X.loc[idx, col] = sm.values(col, ids, dt)
    recompute_diffs(X)
    return X


# =========================================================================== section runners
def eval_perturbed(ctx, rec, section, condition, level, make_X, reps=1):
    """Score every model on a perturbed copy of the eval set (same corruption for every model)."""
    ev = ctx.eval
    y, pers_clean = ev["y"].to_numpy(), C.persistence(ev)
    for rep in range(reps):
        key = dict(section=section, condition=condition, level=level, rep=rep)
        todo = [m for m in ctx.models if not rec.done(**key, model=m)]
        if not todo:
            continue
        rng = np.random.default_rng(1000 + rep)
        Xd = make_X(ev[ctx.features].astype("float64"), rng)     # float64: partial .loc updates stay exact
        X = Xd[ctx.features].to_numpy(np.float32)
        pers = Xd["pm25_lag0"].to_numpy()                    # persistence also sees the corrupted reading
        for m in todo:
            p = ctx.ref(m).predict(X)
            rec.add({**key, "model": m, **score(m, y, p, pers_clean), "persistence_MAE_corrupted":
                     float(np.abs(pers - y).mean())})
        print(f"  {section:8s} {condition:22s} level {level:<6} rep {rep}: done")


def run_noise(ctx):
    rec = Recorder("D1_noise")
    for s in ctx.a.noise_levels:
        eval_perturbed(ctx, rec, "noise", "pollutant sensors", s, lambda X, r, s=s: pollutant_noise(X, s, r), ctx.a.reps)
        eval_perturbed(ctx, rec, "noise", "weather", s, lambda X, r, s=s: weather_noise(X, s, r, ctx.train_std), ctx.a.reps)
        eval_perturbed(ctx, rec, "noise", "pollutants + weather", s,
                       lambda X, r, s=s: weather_noise(pollutant_noise(X, s, r), s, r, ctx.train_std), ctx.a.reps)
    return rec.df


def run_faults(ctx):
    rec = Recorder("D2_faults")
    for f in ctx.a.fault_levels:
        eval_perturbed(ctx, rec, "faults", "spikes x3-x6", f, lambda X, r, f=f: spikes(X, f, r), ctx.a.reps)
        eval_perturbed(ctx, rec, "faults", "frozen sensor 6 h", f, lambda X, r, f=f: frozen(X, f, r), ctx.a.reps)
    return rec.df


def run_missing(ctx):
    rec = Recorder("D3_missing")
    sm = SeasonalMedian(ctx.parts["train"])
    meta = ctx.eval[["StationId", "Datetime"]]
    for mode in ("short MCAR", "long MCAR", "long MNAR"):
        for rate in ctx.a.missing_levels:
            eval_perturbed(ctx, rec, "missing", mode, rate,
                           lambda X, r, rate=rate, mode=mode: outages(X, meta, rate, mode, r, sm), ctx.a.reps)
    return rec.df


def run_groups(ctx):
    rec = Recorder("D4_group_sensitivity")
    measured = {"PM2.5 lags", "PM2.5 rolling", "PM2.5 change", "other pollutants", "fires (past 24-72 h)"}
    groups = {}
    for f, g in ctx.groups.items():
        groups.setdefault(g, []).append(f)
    eval_perturbed(ctx, rec, "groups", "none", 0, lambda X, r: X.copy())
    for g, cols in groups.items():
        if g in measured:
            def mk(X, r, cols=cols):
                X = X.copy()
                for c in cols:
                    v = X[c] * (1 + 0.2 * r.standard_normal(len(X)))
                    X[c] = v.clip(lower=0) if X[c].min() >= 0 else v
                return X
            how = "noise 20% (multiplicative)"
        elif g.startswith("weather"):
            def mk(X, r, cols=cols):
                X = X.copy()
                for c in cols:
                    X[c] = X[c] + 0.2 * ctx.train_std[c] * r.standard_normal(len(X))
                return X
            how = "noise 0.2 sd (additive)"
        else:
            def mk(X, r, cols=cols):                        # discrete / known-in-advance inputs: shuffle rows jointly
                X = X.copy()
                X[cols] = X[cols].to_numpy()[r.permutation(len(X))]
                return X
            how = "permuted"
        eval_perturbed(ctx, rec, "groups", f"{g} [{how}]", 0, mk)
    return rec.df


ELASTIC = [  # feature, change, label, expected sign of the forecast change, physical reason
    ("pm25_lag0", ("mul", 1.10), "PM2.5 now +10%", +1, "more pollution now -> more tomorrow"),
    ("pm25_mean24h", ("mul", 1.10), "PM2.5 24h mean +10%", +1, "persistent load"),
    ("wx_ws10m", ("add", 1.0), "wind +1 m/s", -1, "stronger ventilation disperses PM"),
    ("wx_ws10_mean24h", ("add", 1.0), "24h mean wind +1 m/s", -1, "stronger ventilation"),
    ("wx_t2m", ("add", 2.0), "temperature +2 °C", -1, "deeper mixing layer"),
    ("wx_rh2m", ("add", 10.0), "humidity +10 pp", 0, "ambiguous: hygroscopic growth vs wet season"),
    ("wx_rain_24h", ("add", 5.0), "rain +5 mm in 24h", -1, "wet deposition (wash-out)"),
    ("fire_cnt_300km_72h", ("mul", 2.0), "fires within 300 km x2", +1, "crop-residue smoke"),
]


def run_elastic(ctx):
    rec = Recorder("D5_elasticity")
    ev = ctx.eval
    X0 = ev[ctx.features].to_numpy(np.float32)
    for m in ctx.models:
        if rec.done(model=m):
            continue
        f = ctx.ref(m)
        base = f.predict(X0)
        for feat, (op, v), label, sign, why in ELASTIC:
            if feat not in ctx.features:
                continue
            Xd = ev[ctx.features].copy()
            Xd[feat] = Xd[feat] * v if op == "mul" else Xd[feat] + v
            if feat in ("wx_rh2m",):
                Xd[feat] = Xd[feat].clip(0, 100)
            d = f.predict(Xd.to_numpy(np.float32)) - base
            hi = ev["y"].to_numpy() > C.WARN_THRESHOLD
            if sign == 0:
                agrees = "n/a"
            elif abs(d.mean()) < 0.05:                    # the model does not react to this input at all
                agrees = "flat"
            else:
                agrees = "yes" if np.sign(d.mean()) == sign else "NO"
            rec.add({"model": m, "feature": feat, "change": label, "expected_sign": sign, "reason": why,
                     "mean_change_ugm3": float(d.mean()), "mean_change_pct": float((d / np.maximum(base, 1)).mean() * 100),
                     "mean_change_on_poor_hours": float(d[hi].mean()) if hi.any() else np.nan,
                     "share_rows_changed": float((np.abs(d) > 1e-6).mean()), "sign_as_expected": agrees})
        print(f"  elastic  {m}: done")
    return rec.df


def run_retrain(ctx, rec, section, condition, train_df, eval_sets, tag, seed=C.SEED, extra=None):
    """Retrain every model on train_df and score it on each named eval set (dict name -> DataFrame)."""
    for m in ctx.models:
        if all(rec.done(section=section, condition=condition, model=m, eval_set=e) for e in eval_sets):
            continue
        f, info = ctx.retrain(m, train_df, tag, seed=seed)
        for e, d in eval_sets.items():
            if len(d) == 0:
                continue
            p = f.predict_df(d)
            rec.add({"section": section, "condition": condition, "eval_set": e, "model": m, "seed": seed,
                     "train_rows": info["train_rows"], "train_stations": train_df.StationId.nunique(),
                     **(extra or {}), **score(m, d["y"], p, C.persistence(d))})
    print(f"  {section:8s} {condition:30s}: done")


def run_reference(ctx, rec, section, condition, eval_sets, extra=None):
    """Score the reference models (all of train, row cap) on the same eval sets, for comparison."""
    for m in ctx.models:
        for e, d in eval_sets.items():
            if len(d) == 0 or rec.done(section=section, condition=condition, model=m, eval_set=e):
                continue
            rec.add({"section": section, "condition": condition, "eval_set": e, "model": m, "seed": C.SEED,
                     "train_rows": ctx.ref(m).train_rows, "train_stations": ctx.parts["train"].StationId.nunique(),
                     **(extra or {}), **score(m, d["y"], ctx.ref(m).predict_df(d), C.persistence(d))})


def run_years(ctx):
    rec = Recorder("D6_years")
    tr, ev = ctx.parts["train"], {"val 2019": ctx.parts["val"], "test 2020H1": ctx.parts["test"]}
    yr = tr.Datetime.dt.year
    windows = {"2018 only": [2018], "2017-18": [2017, 2018], "2016-18": [2016, 2017, 2018],
               "2015-17 (no 2018)": [2015, 2016, 2017]}
    run_reference(ctx, rec, "years", "2015-18 (reference)", ev, {"years": 4})
    for name, ys in windows.items():
        d = tr[yr.isin(ys)]
        if len(d) < 1000:
            print(f"  ! years {name}: too few rows, skipped"); continue
        run_retrain(ctx, rec, "years", name, d, ev, f"years_{name.split()[0]}", extra={"years": len(ys)})
    return rec.df


def run_stations(ctx):
    rec = Recorder("D7_stations")
    tr, va = ctx.parts["train"], ctx.parts["val"]
    stations = np.array(sorted(tr.StationId.unique()))
    run_reference(ctx, rec, "stations", "100%", {"all": va, "seen": va}, {"fraction": 1.0, "station_seed": -1})
    for frac in ctx.a.station_fracs:
        for s in range(ctx.a.station_seeds):
            keep = set(np.random.default_rng(100 + s).choice(stations, int(round(frac * len(stations))), replace=False))
            seen = va.StationId.isin(keep)
            ev = {"all": va, "seen": va[seen], "unseen": va[~seen]}
            # reference (trained on all stations) on exactly the same unseen rows, for a like-for-like comparison
            run_reference(ctx, rec, "stations", f"100% on unseen of {int(frac * 100)}% seed {s}",
                          {"unseen": va[~seen]}, {"fraction": 1.0, "station_seed": s, "ref_for": frac})
            run_retrain(ctx, rec, "stations", f"{int(frac * 100)}% seed {s}", tr[tr.StationId.isin(keep)], ev,
                        f"stations_{int(frac * 100)}_{s}", extra={"fraction": frac, "station_seed": s})
    return rec.df


def run_size(ctx):
    rec = Recorder("D8_size")
    tr, va = ctx.parts["train"], {"val 2019": ctx.parts["val"]}
    full = min(ctx.a.row_cap or len(tr), len(tr))
    run_reference(ctx, rec, "size", "100%", va, {"fraction": 1.0})
    for frac in ctx.a.size_fracs:
        d = C.stratified_sample(tr, int(frac * full), seed=11)
        run_retrain(ctx, rec, "size", f"{frac:.0%}", d, va, f"size_{frac}", extra={"fraction": frac})
    return rec.df


def run_seeds(ctx):
    rec = Recorder("D9_seeds")
    va = {"val 2019": ctx.parts["val"]}
    run_reference(ctx, rec, "seeds", f"seed {C.SEED}", va)
    for s in ctx.a.seeds:
        run_retrain(ctx, rec, "seeds", f"seed {s}", ctx.parts["train"], va, f"seed_{s}", seed=s)
    return rec.df


def psi(a, b, bins=10):
    """Population stability index of b against a (quantile bins of a)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    q = np.unique(np.nanquantile(a, np.linspace(0, 1, bins + 1)))
    if len(q) < 3:
        return 0.0
    q[0], q[-1] = -np.inf, np.inf
    pa = np.histogram(a, q)[0] / len(a) + 1e-6
    pb = np.histogram(b, q)[0] / len(b) + 1e-6
    return float(np.sum((pb - pa) * np.log(pb / pa)))


def run_time(ctx):
    rec = Recorder("D10_time_shift")
    va, te = ctx.parts["val"], ctx.parts["test"]
    ev = {"val 2019": va, "2020 Jan-24 Mar (pre-lockdown)": te[te.Datetime < LOCKDOWN],
          "2020 25 Mar-Jun (lockdown)": te[te.Datetime >= LOCKDOWN],
          "2019 Jan-Jun (same months as test)": va[va.Datetime.dt.month <= 6]}
    run_reference(ctx, rec, "time", "reference 2015-18", ev)
    # adversarial validation + PSI
    import lightgbm as lgb
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.metrics import roc_auc_score
    tr = C.stratified_sample(ctx.parts["train"], 100_000, seed=3)
    measured = [f for f in ctx.features if ctx.groups.get(f, "") in
                {"PM2.5 lags", "PM2.5 rolling", "PM2.5 change", "other pollutants", "weather (observed, up to t)",
                 "fires (past 24-72 h)", "missing flags", "fault flags"}]
    av, ps = [], []
    for name, d in [("val 2019", va), ("test 2020H1", te), ("2020 lockdown", te[te.Datetime >= LOCKDOWN])]:
        if len(d) < 100:
            continue
        ds = C.stratified_sample(d, 100_000, seed=3)
        for fs_name, fs in [("measured inputs only", measured), ("all 93 inputs", ctx.features)]:
            X = pd.concat([tr[fs], ds[fs]]).to_numpy(np.float32)
            yl = np.r_[np.zeros(len(tr)), np.ones(len(ds))]
            clf = lgb.LGBMClassifier(n_estimators=200, num_leaves=31, learning_rate=0.1, verbose=-1, n_jobs=ctx.a.n_jobs)
            p = cross_val_predict(clf, X, yl, cv=StratifiedKFold(3, shuffle=True, random_state=0), method="predict_proba")[:, 1]
            clf.fit(X, yl)
            imp = pd.Series(clf.booster_.feature_importance("gain"), index=fs).sort_values(ascending=False)
            av.append({"period": name, "features": fs_name, "AUC": roc_auc_score(yl, p),
                       "top_drift_features": ", ".join(imp.index[:6])})
        for f in measured:
            ps.append({"period": name, "feature": f, "group": ctx.groups.get(f, ""), "PSI": psi(tr[f], ds[f])})
    C.save_table(pd.DataFrame(av), TAB / "D10_adversarial_validation.csv")
    C.save_table(pd.DataFrame(ps).sort_values(["period", "PSI"], ascending=[True, False]), TAB / "D10_psi.csv")
    return rec.df


def run_space(ctx):
    rec = Recorder("D11_space_shift")
    tr, va = ctx.parts["train"], ctx.parts["val"]
    cities = (ctx.a.loco_cities or
              list(va.City.value_counts().index.intersection(tr.City.unique())[:ctx.a.loco_n]))
    for c in cities:
        ev = {"held-out city": va[va.City == c]}
        run_reference(ctx, rec, "space", f"LOCO {c} | in-distribution", ev, {"city": c, "kind": "in-distribution"})
        run_retrain(ctx, rec, "space", f"LOCO {c} | held out", tr[tr.City != c], ev, f"loco_{c}",
                    extra={"city": c, "kind": "held out"})
    north_tr, north_va = tr[tr.lat >= NORTH_LAT], va[va.lat >= NORTH_LAT]
    south_tr, south_va = tr[tr.lat < NORTH_LAT], va[va.lat < NORTH_LAT]
    for name, train_d, target in [("North -> South", north_tr, south_va), ("South -> North", south_tr, north_va)]:
        if len(train_d) < 1000 or len(target) == 0:
            continue
        tgt = name.split("-> ")[1]
        run_reference(ctx, rec, "space", f"{name} | in-distribution", {f"{tgt} 2019": target},
                      {"city": tgt, "kind": "in-distribution"})
        run_retrain(ctx, rec, "space", f"{name} | held out", train_d, {f"{tgt} 2019": target},
                    f"region_{name.split()[0]}", extra={"city": tgt, "kind": "held out"})
    return rec.df


# =========================================================================== figures
def lab(m):
    return C.short(m)


def rel_curves(df, condition_col, level_col, title, fname, xlabel, conditions=None, xlog=False):
    """% change in MAE vs the clean level, one panel per condition, one line per model."""
    if df is None or df.empty:
        return None
    g = df.groupby([condition_col, level_col, "model"])["MAE"].mean().reset_index()
    out = []
    conditions = [c for c in (conditions or list(g[condition_col].unique())) if c in set(g[condition_col])]
    fig, axes = plt.subplots(1, len(conditions), figsize=(4.6 * len(conditions), 4), sharey=True, squeeze=False)
    for ax, cnd in zip(axes[0], conditions):
        s = g[g[condition_col] == cnd]
        for m in [m for m in C.MODEL_ORDER if m in set(s.model)]:
            q = s[s.model == m].sort_values(level_col)
            base = q[q[level_col] == q[level_col].min()]["MAE"].iloc[0]
            pct = 100 * (q["MAE"] / base - 1)
            ax.plot(q[level_col], pct, color=C.COLOR[m], marker=C.MARKER[m], ms=4, label=lab(m))
            out.append(q.assign(pct_change_MAE=pct.values))
        if "persistence_MAE_corrupted" in df:
            pq = df[df[condition_col] == cnd].groupby(level_col)["persistence_MAE_corrupted"].mean().sort_index()
            ax.plot(pq.index, 100 * (pq / pq.iloc[0] - 1), color=C.BASE, ls="--", label="persistence")
        ax.axhline(0, color=C.INK2, lw=0.8)
        ax.set_title(cnd, fontsize=9); ax.set_xlabel(xlabel)
        if xlog:
            ax.set_xscale("symlog", linthresh=0.01)
    axes[0][0].set_ylabel("change in val MAE vs clean (%)")
    axes[0][-1].legend(fontsize=7.5, bbox_to_anchor=(1.01, 1), loc="upper left")
    fig.suptitle(title, x=0.01, ha="left")
    fig.tight_layout()
    C.save_fig(fig, FIG / fname)
    return pd.concat(out) if out else None


def fig_groups(df):
    if df is None or df.empty:
        return
    base = df[df.condition == "none"].set_index("model")["MAE"]
    d = df[df.condition != "none"].assign(pct=lambda x: 100 * (x.MAE / base.reindex(x.model).values - 1))
    piv = d.pivot_table(index="condition", columns="model", values="pct")
    piv = piv[[m for m in C.MODEL_ORDER if m in piv.columns]]
    piv = piv.loc[piv.mean(axis=1).sort_values(ascending=False).index]
    C.save_table(piv.round(3).reset_index(), TAB / "D4_group_sensitivity_pct.csv")
    fig, ax = plt.subplots(figsize=(11, 0.45 * len(piv) + 1.8))
    lim = max(1, float(np.nanmax(np.abs(piv.values))))
    im = ax.imshow(piv.values, aspect="auto", cmap=DIV, norm=TwoSlopeNorm(0, -lim, lim))
    ax.set_xticks(range(piv.shape[1]), [lab(m) for m in piv.columns], rotation=25, ha="right")
    ax.set_yticks(range(len(piv)), piv.index, fontsize=8); ax.grid(False)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            ax.text(j, i, f"{piv.values[i, j]:+.1f}", ha="center", va="center", fontsize=7.5)
    fig.colorbar(im, ax=ax, label="change in val MAE (%)", shrink=0.8)
    ax.set_title("Sensitivity to each input group (perturbed one at a time; orange = worse)")
    C.save_fig(fig, FIG / "D04_group_sensitivity.png")


def fig_elastic(df):
    if df is None or df.empty:
        return
    piv = df.pivot_table(index="change", columns="model", values="mean_change_ugm3")
    piv = piv[[m for m in C.MODEL_ORDER if m in piv.columns]].reindex([e[2] for e in ELASTIC if e[2] in piv.index])
    exp = {e[2]: e[3] for e in ELASTIC}
    fig, ax = plt.subplots(figsize=(11, 0.5 * len(piv) + 1.8))
    lim = max(0.5, float(np.nanmax(np.abs(piv.values))))
    cmap = LinearSegmentedColormap.from_list("d2", ["#1c5cab", "#86b6ef", "#f1f0ec", "#f2a37a", "#c2410c"])
    im = ax.imshow(piv.values, aspect="auto", cmap=cmap, norm=TwoSlopeNorm(0, -lim, lim))
    ax.set_xticks(range(piv.shape[1]), [lab(m) for m in piv.columns], rotation=25, ha="right")
    ax.set_yticks(range(len(piv)), [f"{c}   (expected {'+' if exp[c] > 0 else '−' if exp[c] < 0 else '?'})"
                                    for c in piv.index], fontsize=8)
    ax.grid(False)
    for i, c in enumerate(piv.index):
        for j in range(piv.shape[1]):
            v = piv.values[i, j]
            bad = exp[c] != 0 and np.sign(v) != exp[c] and abs(v) > 0.05
            ax.text(j, i, f"{v:+.2f}{' ✗' if bad else ''}", ha="center", va="center", fontsize=7.5,
                    fontweight="bold" if bad else "normal")
    fig.colorbar(im, ax=ax, label="mean change in forecast (µg/m³)", shrink=0.8)
    ax.set_title("Elasticity: forecast response to one input change (✗ = opposite to the expected physical sign)")
    C.save_fig(fig, FIG / "D05_elasticity.png")


def fig_retrain(df, cond_order, fname, title, eval_sets, xlabel):
    if df is None or df.empty:
        return
    fig, axes = plt.subplots(1, len(eval_sets), figsize=(6.2 * len(eval_sets), 4.2), squeeze=False)
    for ax, e in zip(axes[0], eval_sets):
        s = df[df.eval_set == e]
        order = [c for c in cond_order if c in set(s.condition)]
        for m in [m for m in C.MODEL_ORDER if m in set(s.model)]:
            q = s[s.model == m].groupby("condition")["MAE"].agg(["mean", "std"]).reindex(order)
            ax.errorbar(range(len(order)), q["mean"], yerr=q["std"].fillna(0), color=C.COLOR[m], marker=C.MARKER[m],
                        ms=5, capsize=2, lw=1.6, label=lab(m))
        pers = s.groupby("condition").apply(lambda g: (g.MAE / (1 - g.skill_vs_persistence)).mean(),
                                            include_groups=False).reindex(order)
        ax.plot(range(len(order)), pers.values, color=C.BASE, ls="--", label="persistence")
        ax.set_xticks(range(len(order)), order, rotation=20, ha="right")
        ax.set_title(e); ax.set_ylabel("MAE (µg/m³)"); ax.set_xlabel(xlabel)
    axes[0][-1].legend(fontsize=7.5, bbox_to_anchor=(1.01, 1), loc="upper left")
    fig.suptitle(title, x=0.01, ha="left")
    fig.tight_layout()
    C.save_fig(fig, FIG / fname)


def fig_stations(df):
    if df is None or df.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    helper = df.condition.astype(str).str.startswith("100% on unseen")
    for ax, e in zip(axes, ["seen", "unseen"]):
        s = df[(df.eval_set == e) & ~helper] if e == "seen" else df[(df.eval_set == e) & ~helper]
        if e == "seen":
            s = pd.concat([s, df[(df.condition == "100%") & (df.eval_set == "seen")]]).drop_duplicates()
        for m in [m for m in C.MODEL_ORDER if m in set(s.model)]:
            q = s[s.model == m].groupby("fraction")["MAE"].agg(["mean", "std"]).sort_index()
            ax.errorbar(q.index * 100, q["mean"], yerr=q["std"].fillna(0), color=C.COLOR[m], marker=C.MARKER[m],
                        capsize=2, label=lab(m))
        if e == "unseen":
            r = df[helper].groupby(["ref_for", "model"])["MAE"].mean().reset_index()
            for m in [m for m in C.MODEL_ORDER if m in set(r.model)]:
                q = r[r.model == m].sort_values("ref_for")
                ax.plot(q.ref_for * 100, q.MAE, color=C.COLOR[m], ls=":", lw=1, marker=C.MARKER[m], mfc="none", ms=7)
        ax.set(xlabel="share of stations used for training (%)", ylabel="val 2019 MAE (µg/m³)",
               title=f"{e} stations (bars = spread over draws" + ("; hollow/dotted = reference trained on all stations, same rows)" if e == "unseen" else ")"))
    axes[1].legend(fontsize=7.5, bbox_to_anchor=(1.01, 1), loc="upper left")
    fig.tight_layout()
    C.save_fig(fig, FIG / "D07_stations.png")


def fig_time(df):
    if df is None or df.empty:
        return
    order = ["val 2019", "2019 Jan-Jun (same months as test)", "2020 Jan-24 Mar (pre-lockdown)", "2020 25 Mar-Jun (lockdown)"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4), gridspec_kw={"width_ratios": [1.4, 1, 1.2]})
    models = [m for m in C.MODEL_ORDER if m in set(df.model)]
    w = 0.8 / len(models)
    for i, m in enumerate(models):
        q = df[df.model == m].set_index("eval_set").reindex(order)
        axes[0].bar(np.arange(len(order)) + (i - len(models) / 2 + 0.5) * w, q.skill_vs_persistence, width=w * 0.92,
                    color=C.COLOR[m], label=lab(m))
    axes[0].axhline(0, color=C.INK2, lw=0.8)
    axes[0].set_xticks(range(len(order)), ["2019", "2019 Jan-Jun", "2020 pre-lockdown", "2020 lockdown"])
    axes[0].set_ylabel("skill vs persistence"); axes[0].set_title("Same models, shifting periods")
    axes[0].legend(fontsize=7, ncol=2)
    av_f, ps_f = TAB / "D10_adversarial_validation.csv", TAB / "D10_psi.csv"
    if av_f.exists():
        av = pd.read_csv(av_f)
        piv = av.pivot(index="period", columns="features", values="AUC")
        piv.plot.barh(ax=axes[1], color=["#2a78d6", "#eb6834"][:piv.shape[1]], width=0.7)
        axes[1].axvline(0.5, color=C.INK2, ls=":", lw=1)
        axes[1].set(xlim=(0.4, 1), xlabel="ROC-AUC (0.5 = indistinguishable from 2015-18)",
                    title="Adversarial validation: is the period different?")
        axes[1].legend(fontsize=7.5)
    if ps_f.exists():
        ps = pd.read_csv(ps_f)
        p = ps[ps.period == "test 2020H1"].nlargest(12, "PSI")[::-1]
        axes[2].barh(p.feature, p.PSI, color="#3987e5")
        for x in (0.1, 0.25):
            axes[2].axvline(x, color=C.INK2, ls=":", lw=1)
        axes[2].set(xlabel="PSI vs 2015-18 (0.1 moderate, 0.25 large shift)", title="Most shifted inputs in 2020 H1")
    fig.tight_layout()
    C.save_fig(fig, FIG / "D10_time_shift.png")


def fig_space(df):
    if df is None or df.empty:
        return
    d = df.copy()
    d["pair"] = d.condition.str.split(" \\| ").str[0]
    piv = d.pivot_table(index=["pair", "model"], columns="kind", values="MAE").dropna()
    if piv.empty or "held out" not in piv:
        return
    piv["pct"] = 100 * (piv["held out"] / piv["in-distribution"] - 1)
    t = piv["pct"].unstack("model")
    t = t[[m for m in C.MODEL_ORDER if m in t.columns]]
    C.save_table(piv.reset_index(), TAB / "D11_space_shift_pct.csv")
    fig, ax = plt.subplots(figsize=(11, 0.5 * len(t) + 1.8))
    lim = max(1, float(np.nanmax(np.abs(t.values))))
    im = ax.imshow(t.values, aspect="auto", cmap=DIV, norm=TwoSlopeNorm(0, -lim, lim))
    ax.set_xticks(range(t.shape[1]), [lab(m) for m in t.columns], rotation=25, ha="right")
    ax.set_yticks(range(len(t)), t.index); ax.grid(False)
    for i in range(t.shape[0]):
        for j in range(t.shape[1]):
            ax.text(j, i, f"{t.values[i, j]:+.1f}", ha="center", va="center", fontsize=7.5)
    fig.colorbar(im, ax=ax, label="MAE change when the city/region was never seen (%)", shrink=0.8)
    ax.set_title("Spatial shift: forecasting a new city or region vs a known one (same 2019 rows)")
    C.save_fig(fig, FIG / "D11_space_shift.png")


def fig_seeds(df):
    if df is None or df.empty:
        return
    g = df.groupby("model")["MAE"].agg(["mean", "std", "min", "max"]).reindex(
        [m for m in C.MODEL_ORDER if m in set(df.model)])
    C.save_table(g.reset_index(), TAB / "D9_seed_spread.csv")
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for i, (m, r) in enumerate(g.iterrows()):
        ax.errorbar(r["mean"], i, xerr=[[r["mean"] - r["min"]], [r["max"] - r["mean"]]], fmt=C.MARKER[m],
                    color=C.COLOR[m], capsize=3, ms=7)
        ax.text(r["max"], i, f"  sd {r['std']:.3f}", va="center", fontsize=7.5, color=C.INK2)
    ax.set_yticks(range(len(g)), [lab(m) for m in g.index]); ax.invert_yaxis()
    ax.set(xlabel="val 2019 MAE (µg/m³): min - mean - max over seeds", title="Training randomness (seeds)")
    ax.margins(x=0.15)
    C.save_fig(fig, FIG / "D09_seeds.png")


# =========================================================================== scorecard + summary
def scorecard(res, a):
    """% change in MAE under one standard level of each stress, per model."""
    cols = {}

    def pct_vs(df, cond_sel, base_sel, value="MAE"):
        b = df[base_sel].groupby("model")[value].mean()
        s = df[cond_sel].groupby("model")[value].mean()
        return 100 * (s / b - 1)

    def nearest(levels, x):
        levels = sorted(set(levels))
        return min(levels, key=lambda v: abs(v - x))
    if "noise" in res and not res["noise"].empty:
        d = res["noise"]; lv = nearest(d.level, 0.2)
        for c in ("pollutant sensors", "weather"):
            cols[f"{c} noise {lv:.0%}"] = pct_vs(d, (d.condition == c) & (d.level == lv), (d.condition == c) & (d.level == 0))
    if "faults" in res and not res["faults"].empty:
        d = res["faults"]; lv = nearest(d.level, 0.05)
        cols[f"spikes {lv:.0%} of rows"] = pct_vs(d, (d.condition == "spikes x3-x6") & (d.level == lv),
                                                  (d.condition == "spikes x3-x6") & (d.level == 0))
    if "missing" in res and not res["missing"].empty:
        d = res["missing"]; lv = nearest(d.level, 0.4)
        cols[f"outages {lv:.0%} (long, MNAR)"] = pct_vs(d, (d.condition == "long MNAR") & (d.level == lv),
                                                         (d.condition == "long MNAR") & (d.level == 0))
    if "years" in res and not res["years"].empty:
        d = res["years"][res["years"].eval_set == "val 2019"]
        cols["train on 2018 only"] = pct_vs(d, d.condition == "2018 only", d.condition == "2015-18 (reference)")
    if "stations" in res and not res["stations"].empty:
        d = res["stations"]
        f = min(d.fraction[d.fraction < 1], default=None)
        if f is not None:
            ref_rows = (d.eval_set == "unseen") & (d.condition.astype(str).str.startswith(f"100% on unseen of {int(f * 100)}%"))
            cols[f"unseen stations ({f:.0%} trained)"] = pct_vs(d, (d.fraction == f) & (d.eval_set == "unseen"), ref_rows)
    if "space" in res and not res["space"].empty:
        d = res["space"]; loco = d.condition.str.startswith("LOCO")
        cols["new city (LOCO mean)"] = (pct_vs(d, loco & (d.kind == "held out"), loco & (d.kind == "in-distribution")))
    if "time" in res and not res["time"].empty:
        d = res["time"]
        b = d[d.eval_set == "val 2019"].set_index("model")["skill_vs_persistence"]
        s = d[d.eval_set == "2020 25 Mar-Jun (lockdown)"].set_index("model")["skill_vs_persistence"]
        cols["lockdown: skill change (pts)"] = 100 * (s - b)
    if not cols:
        return None
    t = pd.DataFrame(cols)
    t = t.reindex([m for m in C.MODEL_ORDER if m in t.index])
    C.save_table(t.round(3).reset_index().rename(columns={"index": "model"}), TAB / "D12_scorecard.csv")
    fig, ax = plt.subplots(figsize=(1.5 * t.shape[1] + 3, 0.5 * len(t) + 2))
    vals = t.copy()
    if "lockdown: skill change (pts)" in vals:
        vals["lockdown: skill change (pts)"] *= -1              # lower skill = worse -> same colour direction
    lim = max(1, float(np.nanmax(np.abs(vals.values))))
    im = ax.imshow(vals.values, aspect="auto", cmap=DIV, norm=TwoSlopeNorm(0, -lim, lim))
    ax.set_xticks(range(t.shape[1]), t.columns, rotation=25, ha="right", fontsize=8)
    ax.set_yticks(range(len(t)), [lab(m) for m in t.index]); ax.grid(False)
    for i in range(t.shape[0]):
        for j in range(t.shape[1]):
            v = t.values[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, label="% change in MAE (orange = worse, blue = better)", shrink=0.8)
    ax.set_title("Robustness scorecard (% change in MAE vs the unstressed reference; last column: skill points)")
    C.save_fig(fig, FIG / "D12_scorecard.png")
    return t


def write_summary(res, sc, a):
    L = ["# Experiment D: key numbers from this run", "",
         f"Reference models: tuned Phase 3 settings, trained on 2015-18, row cap {a.row_cap or 'none'} "
         f"(stratified by station x month). Test-time stresses scored on a {a.eval_rows:,}-row stratified sample "
         "of 2019. Percentages are changes in MAE relative to the unstressed reference.", ""]

    def worst_best(series, unit="%"):
        s = series.dropna().sort_values()
        return (f"most robust {s.index[0]} ({s.iloc[0]:+.1f}{unit}), least robust {s.index[-1]} "
                f"({s.iloc[-1]:+.1f}{unit})")
    if sc is not None:
        L += ["## Scorecard", "", "| model | " + " | ".join(sc.columns) + " |", "|---" * (sc.shape[1] + 1) + "|"]
        L += ["| " + m + " | " + " | ".join(f"{v:+.1f}" for v in r.values) + " |" for m, r in sc.iterrows()] + [""]
        for c in sc.columns:
            if "skill" in c:
                L.append(f"- {c}: " + worst_best(-sc[c], " pts lost"))
            else:
                L.append(f"- {c}: " + worst_best(sc[c]))
        rank = sc.drop(columns=[c for c in sc.columns if "skill" in c]).rank(axis=0).mean(axis=1).sort_values()
        L.append(f"- Average robustness rank (1 = most robust): " + ", ".join(f"{m} {r:.1f}" for m, r in rank.items()) + ".")
    d = res.get("noise")
    if d is not None and not d.empty:
        g = d[d.condition == "pollutant sensors"].groupby(["level", "model"])["MAE"].mean().unstack()
        pers = d[d.condition == "pollutant sensors"].groupby("level")["persistence_MAE_corrupted"].mean()
        top = g.index.max()
        L += ["", "## Noise", "",
              f"- With {top:.0%} pollutant-sensor noise the models' MAE rises by "
              f"{100 * (g.loc[top] / g.loc[0] - 1).min():.1f}% to {100 * (g.loc[top] / g.loc[0] - 1).max():.1f}%; "
              f"persistence rises by {100 * (pers.loc[top] / pers.loc[0] - 1):.1f}% (it copies the noisy reading directly)."]
    d = res.get("missing")
    if d is not None and not d.empty:
        L += ["", "## Missing data", ""]
        for mode in d.condition.unique():
            g = d[d.condition == mode].groupby(["level", "model"])["MAE"].mean().unstack()
            top = g.index.max()
            L.append(f"- {mode}, {top:.0%} outages: MAE change {100 * (g.loc[top] / g.loc[0] - 1).min():+.1f}% to "
                     f"{100 * (g.loc[top] / g.loc[0] - 1).max():+.1f}%.")
    d = res.get("elastic")
    if d is not None and not d.empty:
        bad = d[d.sign_as_expected == "NO"]
        L += ["", "## Elasticity (physical sanity)", "",
              f"- {int((d.sign_as_expected == 'yes').sum())} of {int((d.sign_as_expected != 'n/a').sum())} "
              "model x input responses have the expected physical sign; "
              f"{int((d.sign_as_expected == 'flat').sum())} are flat (|mean change| < 0.05 µg/m³, the model ignores "
              f"that input there) and {int((d.sign_as_expected == 'NO').sum())} have the opposite sign."]
        if len(bad):
            L.append("- Opposite sign: " + "; ".join(f"{r.model} / {r.change} ({r.mean_change_ugm3:+.2f} µg/m³)"
                                                     for r in bad.itertuples()) + ".")
        w = d[d.feature == "wx_ws10m"]
        if len(w):
            L.append("- Wind +1 m/s changes the forecast by " + ", ".join(
                f"{r.model} {r.mean_change_ugm3:+.2f}" for r in w.itertuples()) + " µg/m³.")
    d = res.get("groups")
    if d is not None and not d.empty and (TAB / "D4_group_sensitivity_pct.csv").exists():
        g = pd.read_csv(TAB / "D4_group_sensitivity_pct.csv").set_index("condition")
        L += ["", "## Input groups", "", "- Largest MAE increase when one group is perturbed (mean over models): " +
              ", ".join(f"{i} {v:+.1f}%" for i, v in g.mean(axis=1).sort_values(ascending=False).head(4).items()) + "."]
    d = res.get("years")
    if d is not None and not d.empty:
        v = d[d.eval_set == "val 2019"].pivot_table(index="condition", columns="model", values="MAE")
        L += ["", "## Training years (val 2019 MAE, mean over models)", ""] + [
            f"- {c}: {v.loc[c].mean():.2f}" for c in v.index]
    d = res.get("stations")
    if d is not None and not d.empty:
        dd = d[~d.condition.astype(str).str.startswith("100% on unseen")]
        s = dd[dd.eval_set.isin(["seen", "unseen"])].groupby(["fraction", "eval_set"])["MAE"].mean().unstack()
        L += ["", "## Stations (val MAE, mean over models and draws)", ""]
        for f, r in s.iterrows():
            if f >= 1:
                continue
            ref = d[(d.eval_set == "unseen") & d.condition.astype(str).str.startswith(f"100% on unseen of {int(f * 100)}%")]["MAE"].mean()
            L.append(f"- trained on {f:.0%} of stations: seen {r.get('seen', np.nan):.2f}, unseen {r.get('unseen', np.nan):.2f} "
                     f"(reference trained on all stations, same unseen rows: {ref:.2f})")
    d = res.get("time")
    if d is not None and not d.empty:
        s = d.groupby("eval_set")["skill_vs_persistence"].mean()
        L += ["", "## Time shift (skill vs persistence, mean over models)", ""] + [f"- {k}: {v:+.3f}" for k, v in s.items()]
        if (TAB / "D10_adversarial_validation.csv").exists():
            av = pd.read_csv(TAB / "D10_adversarial_validation.csv")
            L += [f"- Adversarial AUC {r.period} ({r.features}): {r.AUC:.3f}; top drifting: {r.top_drift_features}"
                  for r in av.itertuples()]
    d = res.get("seeds")
    if d is not None and not d.empty:
        g = d.groupby("model")["MAE"].agg(["std", "mean"])
        L += ["", "## Seeds", "", "- MAE standard deviation over seeds: " +
              ", ".join(f"{m} {r['std']:.3f}" for m, r in g.iterrows()) +
              ". Differences between models smaller than about 2 sd are within training noise."]
    (OUT / "D_summary.md").write_text("\n".join(L) + "\n")
    print("  saved", (OUT / "D_summary.md").relative_to(C.HERE))


# =========================================================================== main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sections", nargs="*", default=ALL_SECTIONS, help=f"any of {ALL_SECTIONS}")
    ap.add_argument("--models", nargs="*", default=None, help=f"subset of {C.MODEL_ORDER}")
    ap.add_argument("--row-cap", type=int, default=200_000,
                    help="training rows for the reference and every retrained model (0 = all rows)")
    ap.add_argument("--eval-rows", type=int, default=250_000, help="2019 rows used for the test-time stresses")
    ap.add_argument("--n-jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2),
                    help="threads per model (default: half the cores; -1 = all cores, which makes LightGBM/XGBoost "
                         "slow down badly whenever another process is busy on the machine)")
    ap.add_argument("--reps", type=int, default=2, help="random repetitions of each test-time corruption")
    ap.add_argument("--noise-levels", nargs="*", type=float, default=[0, 0.05, 0.1, 0.2, 0.3, 0.5])
    ap.add_argument("--fault-levels", nargs="*", type=float, default=[0, 0.01, 0.02, 0.05, 0.1])
    ap.add_argument("--missing-levels", nargs="*", type=float, default=[0, 0.1, 0.2, 0.4, 0.6])
    ap.add_argument("--station-fracs", nargs="*", type=float, default=[0.25, 0.5, 0.75])
    ap.add_argument("--station-seeds", type=int, default=2)
    ap.add_argument("--size-fracs", nargs="*", type=float, default=[0.05, 0.1, 0.25, 0.5])
    ap.add_argument("--seeds", nargs="*", type=int, default=[1, 2])
    ap.add_argument("--loco-n", type=int, default=5, help="number of largest cities to hold out")
    ap.add_argument("--loco-cities", nargs="*", default=None, help="explicit cities to hold out")
    ap.add_argument("--keep-models", action="store_true", help="keep every retrained model on disk")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto",
                    help="XGBoost/CatBoost device (auto = CUDA if PyTorch sees a GPU, as in phase 3)")
    a = ap.parse_args()
    a.row_cap = a.row_cap or None
    a.use_gpu = a.device == "cuda" or (a.device == "auto" and C.cuda_available())
    TAB.mkdir(parents=True, exist_ok=True)
    (OUT / "D_environment.json").write_text(pd.Series({**C.environment_info(), **{k: str(v) for k, v in vars(a).items()}})
                                            .to_json(indent=2))
    ctx = Ctx(a)
    print(f"[D] models: {ctx.models}; row cap {a.row_cap}; eval rows {len(ctx.eval):,}; "
          f"XGBoost/CatBoost on {'CUDA' if a.use_gpu else 'CPU'}; {a.n_jobs} threads per model")
    # which phase 3 settings every model was rebuilt from (for the report)
    C.save_table(pd.DataFrame([{"model": m, **{k: (json.dumps(v) if k == "params" else v)
                                               for k, v in C.model_config(m).items()},
                                "row_cap": min(c for c in (C.MODEL_ROW_CAP.get(m), a.row_cap) if c)
                                if (C.MODEL_ROW_CAP.get(m) or a.row_cap) else None}
                               for m in ctx.models]), TAB / "D0_models.csv")
    print("[D] reference models (2015-18)")
    for m in ctx.models:
        ctx.ref(m)
    runners = {"noise": run_noise, "faults": run_faults, "missing": run_missing, "groups": run_groups,
               "elastic": run_elastic, "years": run_years, "stations": run_stations, "size": run_size,
               "seeds": run_seeds, "time": run_time, "space": run_space}
    res = {}
    for s in ALL_SECTIONS:
        if s in a.sections:
            print(f"\n[D] section: {s}")
            res[s] = runners[s](ctx)
        else:                                               # reuse earlier results for the scorecard
            f = {"noise": "D1_noise", "faults": "D2_faults", "missing": "D3_missing", "groups": "D4_group_sensitivity",
                 "elastic": "D5_elasticity", "years": "D6_years", "stations": "D7_stations", "size": "D8_size",
                 "seeds": "D9_seeds", "time": "D10_time_shift", "space": "D11_space_shift"}[s]
            if (TAB / f"{f}.csv").exists():
                res[s] = pd.read_csv(TAB / f"{f}.csv")
    print("\n[D] figures")
    rel_curves(res.get("noise"), "condition", "level", "Sensor noise at forecast time (2019; dashed = persistence)",
               "D01_noise.png", "noise level (σ)", ["pollutant sensors", "weather", "pollutants + weather"])
    rel_curves(res.get("faults"), "condition", "level", "Sensor faults in the current PM2.5 reading (2019)",
               "D02_faults.png", "share of rows affected", ["spikes x3-x6", "frozen sensor 6 h"])
    rel_curves(res.get("missing"), "condition", "level", "Station outages at forecast time (2019)",
               "D03_missing.png", "outage rate", ["short MCAR", "long MCAR", "long MNAR"])
    fig_groups(res.get("groups"))
    fig_elastic(res.get("elastic"))
    fig_retrain(res.get("years"), ["2018 only", "2017-18", "2016-18", "2015-18 (reference)", "2015-17 (no 2018)"],
                "D06_years.png", "Fewer or different training years (same row cap)", ["val 2019", "test 2020H1"],
                "training years")
    fig_stations(res.get("stations"))
    if res.get("size") is not None and not res["size"].empty:
        d = res["size"].copy(); d["condition"] = d["fraction"].map(lambda f: f"{f:.0%}")
        fig_retrain(d, [f"{f:.0%}" for f in sorted(d.fraction.unique())], "D08_size.png",
                    "Fewer training rows (stratified)", ["val 2019"], "share of the reference training rows")
    fig_seeds(res.get("seeds"))
    fig_time(res.get("time"))
    fig_space(res.get("space"))
    sc = scorecard(res, a)
    write_summary(res, sc, a)
    print("\n[D] done ->", OUT)


if __name__ == "__main__":
    main()
