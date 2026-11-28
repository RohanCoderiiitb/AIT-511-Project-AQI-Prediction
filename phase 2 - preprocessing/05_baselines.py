"""Step 5: baselines every model must beat (same splits, same target).

persistence : y_hat(t+24) = PM2.5(t)  (at a 24 h horizon this is also "same hour yesterday")
climatology : mean PM2.5 for station x month x hour of the target time
              (fallback: city x month x hour, then month x hour, for stations with no history).
              Train and val use 2015-18 means. Test uses 2015-19 means, matching the models,
              which are refitted on train + val before the single 2020 test score.
Metrics     : MAE, RMSE, R2, MAE on the top-10% most polluted hours, skill vs persistence,
              and for the "Poor or worse" warning (PM2.5 > 90, applied per hour): precision, recall, F1.
Output      : tables/baselines.csv
"""
import numpy as np
import pandas as pd
import config as C

def metrics(y, p):
    e = p - y
    top = y >= np.quantile(y, 0.9)
    warn_t, warn_p = y > 90, p > 90
    tp = (warn_t & warn_p).sum(); prec = tp / max(warn_p.sum(), 1); rec = tp / max(warn_t.sum(), 1)
    return {"MAE": np.abs(e).mean(), "RMSE": np.sqrt((e ** 2).mean()),
            "R2": 1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum(), "MAE_top10pct": np.abs(e[top]).mean(),
            "warn_precision": prec, "warn_recall": rec, "warn_F1": 2 * prec * rec / max(prec + rec, 1e-9)}

def main():
    d = pd.read_parquet(C.OUT / "features.parquet",
                        columns=["StationId", "City", "Datetime", "y", "split", "pm25_lag0", "month"])
    d["hour"] = d.Datetime.dt.hour            # target hour = same clock hour (24 h ahead)
    def climatology(history, target):
        clim = target["y"] * np.nan
        for keys in (["StationId", "month", "hour"], ["City", "month", "hour"], ["month", "hour"]):
            m = history.groupby(keys).y.mean().rename("_c")
            clim = clim.fillna(pd.Series(target[keys].merge(m, left_on=keys, right_index=True, how="left")["_c"].values, index=target.index))
        return clim

    d["climatology"] = np.nan
    fit_val = d.split.isin(["train", "val"])
    d.loc[fit_val, "climatology"] = climatology(d[d.split == "train"], d[fit_val])
    is_test = d.split == "test"
    d.loc[is_test, "climatology"] = climatology(d[d.split.isin(["train", "val"])], d[is_test])
    rows = []
    for split in ["train", "val", "test"]:
        s = d[d.split == split]
        base = None
        for name, col in [("persistence", "pm25_lag0"), ("climatology", "climatology")]:
            r = metrics(s.y.values.astype("float64"), s[col].values.astype("float64"))
            if name == "persistence":
                base = r["MAE"]
            r.update(split=split, baseline=name, rows=len(s), skill_vs_persistence=1 - r["MAE"] / base)
            rows.append(r)
    res = pd.DataFrame(rows)[["split", "baseline", "rows", "MAE", "RMSE", "R2", "MAE_top10pct",
                              "skill_vs_persistence", "warn_precision", "warn_recall", "warn_F1"]]
    res.to_csv(C.TABLES / "baselines.csv", index=False)
    print(res.round(3).to_string(index=False))
    print("\nshare of target hours > 90 (Poor+):", d.groupby("split").y.apply(lambda v: round(float((v > 90).mean()), 3)).to_dict())

if __name__ == "__main__":
    main()
