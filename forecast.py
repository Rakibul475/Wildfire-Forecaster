"""Wildfire hotspot forecaster: which grid cells will have active fire next week?

Data: NASA FIRMS MODIS satellite fire detections (see fetch_firms.py), California,
2014-2025, aggregated to 0.5 degree cells (about 50 x 55 km) by week.

The model is compared with two baselines a fire agency could use for free:
    persistence   - a cell burning this week burns next week
    climatology   - how often this cell burned in this week of the year in past years

Usage:
    python forecast.py                    # uses weekly_grid.csv (or builds it from firms_raw.csv)
    python forecast.py --test-from 2024-01-01
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

OUT = Path(__file__).parent
CELL = 0.5
BBOX = (-125, 32, -114, 42)   # west, south, east, north


def build_grid(raw_csv):
    """Detections -> one row per (cell, week) with count and total fire power. Empty cells kept."""
    df = pd.read_csv(raw_csv, parse_dates=["acq_date"])
    df = df[df.confidence >= 30]                       # drop low-confidence MODIS detections
    df = df[df.type.isin([0])] if "type" in df else df  # type 0 = vegetation fire (not volcano/industrial)
    df["cx"] = ((df.longitude - BBOX[0]) // CELL).astype(int)
    df["cy"] = ((df.latitude - BBOX[1]) // CELL).astype(int)
    df["week"] = df.acq_date.dt.to_period("W-SUN").dt.start_time
    g = df.groupby(["cx", "cy", "week"]).agg(detections=("frp", "size"), frp=("frp", "sum")).reset_index()

    # Only cells that ever burned are modelled (ocean and desert cells add nothing).
    cells = g[["cx", "cy"]].drop_duplicates()
    weeks = pd.date_range(df.week.min(), df.week.max(), freq="7D")
    full = cells.merge(pd.DataFrame({"week": weeks}), how="cross")
    full = full.merge(g, on=["cx", "cy", "week"], how="left").fillna({"detections": 0, "frp": 0})
    full["lon"] = BBOX[0] + (full.cx + 0.5) * CELL
    full["lat"] = BBOX[1] + (full.cy + 0.5) * CELL
    return full.sort_values(["cx", "cy", "week"]).reset_index(drop=True)


def add_features(g, train_end):
    g = g.copy()
    key = ["cx", "cy"]
    by = g.groupby(key, sort=False)
    g["fire"] = (g.detections > 0).astype(int)
    g["target"] = by.fire.shift(-1)                    # fire in the cell next week
    g["log_det"] = np.log1p(g.detections)
    g["log_frp"] = np.log1p(g.frp)
    for k in (1, 2, 3):
        g[f"log_det_lag{k}"] = by.log_det.shift(k)
    g["fire_weeks_last4"] = by.fire.transform(lambda s: s.rolling(4, min_periods=1).sum())
    g["fire_weeks_last12"] = by.fire.transform(lambda s: s.rolling(12, min_periods=1).sum())
    g["same_week_last_year"] = by.log_det.shift(51) + by.log_det.shift(52) + by.log_det.shift(53)
    # weeks since this cell last burned
    last = g.week.where(g.fire == 1)
    g["weeks_since_fire"] = ((g.week - last.groupby([g.cx, g.cy]).ffill()).dt.days / 7).fillna(999).clip(upper=999)

    # Neighbours: detections in the 8 surrounding cells this week (fires spread and spot).
    wide = g.pivot_table(index="week", columns=["cx", "cy"], values="log_det", fill_value=0)
    nb = []
    for (cx, cy) in wide.columns:
        cols = [(cx + dx, cy + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)
                if (dx or dy) and (cx + dx, cy + dy) in wide.columns]
        s = wide[cols].sum(axis=1) if cols else pd.Series(0, index=wide.index)
        nb.append(pd.DataFrame({"week": wide.index, "cx": cx, "cy": cy, "neighbour_log_det": s.values}))
    g = g.merge(pd.concat(nb), on=["week", "cx", "cy"], how="left")
    g["neighbour_log_det_lag1"] = g.groupby(key).neighbour_log_det.shift(1)

    # Season
    woy = g.week.dt.isocalendar().week.astype(int).clip(upper=52)   # fold rare week 53 into 52
    g["woy"] = woy
    g["woy_sin"], g["woy_cos"] = np.sin(2 * np.pi * woy / 52), np.cos(2 * np.pi * woy / 52)

    # Climatology from training years only: share of weeks with fire, same cell, week of year +-2.
    tr = g[g.week < train_end]
    rate = tr.groupby(key + ["woy"]).target.mean().reset_index()
    shifted = [rate.assign(woy=(rate.woy + off - 1) % 52 + 1) for off in range(-2, 3)]
    c = pd.concat(shifted).groupby(key + ["woy"]).target.mean().rename("climatology").reset_index()
    g = g.merge(c, on=key + ["woy"], how="left").fillna({"climatology": 0})
    return g


FEATURES = ["log_det", "log_frp", "log_det_lag1", "log_det_lag2", "log_det_lag3",
            "fire_weeks_last4", "fire_weeks_last12", "same_week_last_year", "weeks_since_fire",
            "neighbour_log_det", "neighbour_log_det_lag1", "woy_sin", "woy_cos",
            "climatology", "lat", "lon"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-from", default="2023-01-01")
    a = ap.parse_args()
    test_from = pd.Timestamp(a.test_from)

    grid_csv = OUT / "weekly_grid.csv"
    if not grid_csv.exists():
        build_grid(OUT / "firms_raw.csv").to_csv(grid_csv, index=False)
    g = pd.read_csv(grid_csv, parse_dates=["week"])
    g = add_features(g, test_from).dropna(subset=["target", "log_det_lag3"])
    g = g[g.week >= g.week.min() + pd.Timedelta(weeks=53)]

    tr, te = g[g.week < test_from], g[g.week >= test_from]
    model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                           l2_regularization=1.0, random_state=0)
    model.fit(tr[FEATURES], tr.target)
    p = model.predict_proba(te[FEATURES])[:, 1]
    y = te.target.values

    preds = {"Persistence (burning now)": te.fire.values.astype(float),
             "Climatology (seasonal history)": te.climatology.values,
             "Gradient boosting": p}
    new = te.fire.values == 0          # new ignitions: cell not burning this week
    rows = []
    rng = np.random.default_rng(0)
    for name, s in preds.items():
        # Watch list: if crews can watch only the 20 riskiest cells each week, what share of
        # next week's burning cells are on the list? (tiny random jitter breaks ties fairly)
        r = te[["week"]].assign(s=s + rng.uniform(0, 1e-6, len(s)), y=y)
        r["rank"] = r.groupby("week").s.rank(ascending=False)
        top20 = r[r["rank"] <= 20].y.sum() / r.y.sum()
        rows.append(dict(model=name, roc_auc=roc_auc_score(y, s), pr_auc=average_precision_score(y, s),
                         brier=brier_score_loss(y, np.clip(s, 0, 1)),
                         pr_auc_new_fires=average_precision_score(y[new], s[new]),
                         share_of_fires_in_top20_watchlist=top20))
    metrics = pd.DataFrame(rows).round(3)
    metrics.to_csv(OUT / "metrics.csv", index=False)
    print(f"Train {tr.week.min().date()} to {tr.week.max().date()}, test {te.week.min().date()} to "
          f"{te.week.max().date()}; {g[['cx','cy']].drop_duplicates().shape[0]} cells; "
          f"{y.mean():.1%} of cell-weeks have fire\n")
    print(metrics.to_string(index=False))

    out = te[["week", "lat", "lon", "detections", "target"]].copy()
    out["fire_probability_next_week"] = p.round(4)
    out.to_csv(OUT / "test_predictions.csv", index=False)

    # Chart: one busy test week as a map, plus how risk tracks actual fire over time.
    busiest = te.groupby("week").target.sum().idxmax()
    wk = te[te.week == busiest].assign(p=p[te.week.values == busiest])
    fig, ax = plt.subplots(1, 3, figsize=(17, 5.6), gridspec_kw={"width_ratios": [1, 1, 1.5]})
    for axi, col, title in [(ax[0], "p", f"Predicted fire risk for week of {(busiest + pd.Timedelta(weeks=1)).date()}"),
                            (ax[1], "target", "What actually burned that week")]:
        sc = axi.scatter(wk.lon, wk.lat, c=wk[col], cmap="YlOrRd", vmin=0, vmax=1, s=40, marker="s")
        axi.set(title=title, xlabel="Longitude", ylabel="Latitude", aspect="equal")
    fig.colorbar(sc, ax=ax[:2], shrink=0.7, label="Probability / fire (1)")
    ts = te.assign(p=p).groupby("week").agg(expected=("p", "sum"), actual=("target", "sum"))
    ax[2].plot(ts.index, ts.actual, color="#d93025", lw=1.5, label="Cells that burned next week")
    ax[2].plot(ts.index, ts.expected, color="#1a73e8", lw=1.5, label="Model's expected number")
    ax[2].set(title="Fire activity across California, test period", ylabel="Grid cells with fire")
    ax[2].legend(frameon=False)
    ax[2].xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
    ax[2].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    for a_ in ax:
        a_.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "forecast.png", dpi=110, bbox_inches="tight")


if __name__ == "__main__":
    main()
