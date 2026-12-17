#!/usr/bin/env python
"""Droplet number of every cloud pass, one row per aircraft campaign (companion to aircraft_pnsd_overview.py).

    python aircraft_nd_overview.py        # figures/aircraft/aircraft_nd_overview.png + results/aircraft/aircraft_nd_overview.csv

Campaigns and their order (regime, then name) are those of aircraft_pnsd_overview.py. Per campaign one build: the
one listed in SOURCES (plot_s_at_ddelta.py), else the one with the most passes. Nd is CDNC of that build: the in-cloud
mean droplet number per pass (droplet probe over 2-50 um near cloud base, as built). Each dot is one pass (jittered
vertically), coloured by regime; the black tick is the median, the bar the 25-75 % range. Right margin: passes / flight
days and the median Nd.
"""
import os
import sys

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from aircraft_pnsd_overview import REGIME_ORDER, collect  # noqa: E402
from plot_s_at_ddelta import REG_COL  # noqa: E402

OUT = "figures/aircraft/aircraft_nd_overview.png"


def main():
    t, _ = collect()
    main_build = (t.sort_values(["listed", "passes"], ascending=[False, False])
                   .drop_duplicates("campaign").set_index("campaign"))
    camps = list(dict.fromkeys(t.campaign))               # overview order
    rows, nd = [], {}
    for c in camps:
        r = main_build.loc[c]
        with xr.open_dataset(f"results/aircraft/{r.build}.nc") as ds:
            y = ds["CDNC"].values.astype(float)
            days = pd.DatetimeIndex(ds.time.values).normalize()
        ok = np.isfinite(y) & (y > 0)
        nd[c] = y[ok]
        rows.append(dict(campaign=c, regime=r.regime, quality=r.quality, build=r.build, passes=int(ok.sum()),
                         flight_days=days[ok].nunique(), Nd_p25=np.percentile(y[ok], 25), Nd_median=np.median(y[ok]),
                         Nd_p75=np.percentile(y[ok], 75), Nd_min=y[ok].min(), Nd_max=y[ok].max()))
    s = pd.DataFrame(rows)
    os.makedirs("results/aircraft", exist_ok=True)
    s.to_csv("results/aircraft/aircraft_nd_overview.csv", index=False, float_format="%.4g")
    with pd.option_context("display.width", 200, "display.max_rows", 100):
        print(s.to_string(index=False, float_format=lambda v: f"{v:.3g}"))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 8,
                         "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
    n = len(s)
    fig, ax = plt.subplots(figsize=(7.2, 0.27 * n + 0.9))
    rng = np.random.default_rng(0)
    for i, r in s.iterrows():
        yv = nd[r.campaign]
        col = REG_COL.get(r.regime, "#7f7f7f")
        ax.scatter(yv, i + rng.uniform(-0.28, 0.28, yv.size), s=5, color=col, alpha=0.45, lw=0, zorder=2)
        ax.plot([r.Nd_p25, r.Nd_p75], [i, i], color="k", lw=1.2, zorder=3)
        ax.plot([r.Nd_median] * 2, [i - 0.33, i + 0.33], color="k", lw=2, zorder=4)
        ax.text(1.005, i, f"{r.passes} / {r.flight_days}   {r.Nd_median:.0f}", transform=ax.get_yaxis_transform(),
                va="center", fontsize=7)
    ax.text(1.005, -1.0, "passes / days   median", transform=ax.get_yaxis_transform(), va="center", fontsize=7,
            color="#555555")
    lab = [c + (f" ({q})" if q in ("parked", "low", "slope only") else "") for c, q in zip(s.campaign, s.quality)]
    ax.set_yticks(range(n), lab)
    ax.set_ylim(n - 0.5, -1.5)
    ax.set_xscale("log")
    ax.set_xlim(3, 3000)
    ax.set_xlabel("in-cloud droplet number per pass, N$_d$ (cm$^{-3}$)")
    ax.grid(axis="x", alpha=0.3, lw=0.4, which="major")
    for g in REGIME_ORDER:                                  # thin separators between regimes
        idx = s.index[s.regime == g]
        if len(idx) and idx.max() < n - 1:
            ax.axhline(idx.max() + 0.5, color="#bbbbbb", lw=0.6)
    handles = [plt.Line2D([], [], marker="o", ls="", color=REG_COL.get(g, "#7f7f7f"), label=g)
               for g in REGIME_ORDER if g in set(s.regime)]
    ax.legend(handles=handles, loc="lower right", fontsize=7, markerscale=0.8)
    ax.set_title("Droplet number of every near-base cloud pass by aircraft campaign (median tick, 25-75 % bar)",
                 loc="left", fontsize=8)
    fig.tight_layout()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT, dpi=200)
    plt.close(fig)
    print(f"\n{n} campaigns, {int(s.passes.sum())} passes -> {OUT}")


if __name__ == "__main__":
    main()
