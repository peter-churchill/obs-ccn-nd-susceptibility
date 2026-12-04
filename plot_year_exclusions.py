#!/usr/bin/env python
"""Why some Cloudnet years are left out of the synthesis: one row per site (Mace Head, Hyytiala, Norunda).

    python plot_year_exclusions.py            # -> figures/synthesis/year_exclusions.png + results/year_exclusions.csv
    python plot_year_exclusions.py --dcut 50 --sites Hyytiälä   # N(>50 nm) instead -> ..._n50.png/.csv

Per site, from the build that still holds every year (same screens as the quicklook: cloud_frac >= 0.5,
cloud base <= 2000 m, cloud top <= 3000 m):
  (a) Nd / N(>100 nm) per year: median and 25-75 % of hours; tick labels give the hours per year
  (b) Nd against N(>100 nm): median Nd in equal-count bins of N(>100), kept years vs left-out years, 25-75 % shaded,
      with the 1:1 line. Same aerosol, different Nd = an offset in the retrieval input, not a different regime.
  (c) share of hours with Nd above the total particle number N_total (droplets cannot outnumber particles)
Years with fewer than --min-hours hours are left out of (a) and (c) and counted in the caption line.
"""
import argparse
import os

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, FuncFormatter, NullFormatter

SITES = [
    dict(label="Mace Head", file="results/mace-head/mace-head_cloudnet_gen.nc", drop=[2020, 2021],
         why="2020-21 (Cloudnet website der) left out; 2008-12 der generated from categorize"),
    dict(label="Hyytiälä", file="results/hyytiala/hyytiala_cloudnet_gen.nc", drop=[2014, 2022],
         why="2014 (der generated from categorize) and 2022 left out"),
    dict(label="Norunda", file="results/norunda/norunda_cloudnet.nc", drop=[],
         drop_range=("2024-01-01", "2025-06-30"),
         why="May 2024 - Jun 2025 left out (between the two radar gaps; site_timeseries_qc.py)"),
]
KEPT, DROP = "#3B6FB6", "#E07B00"           # blue / orange: safe for colour-vision deficiency


def load(path, dcut=100):
    ds = xr.open_dataset(path)
    t = pd.DatetimeIndex(ds.time.values)
    m = ds.cloud_frac.values >= 0.5
    if "cloud_base_height" in ds:
        m &= ds.cloud_base_height.values <= 2000
    if "cloud_top_height" in ds:
        m &= ds.cloud_top_height.values <= 3000
    d = ds.diameter.values
    n100 = ds.CCN.values[:, int(np.argmin(np.abs(d - dcut)))]   # column "N100" holds N(>dcut)
    y = ds.CDNC.values
    ntot = ds.N_tot.values if "N_tot" in ds else np.full(len(t), np.nan)
    ok = m & np.isfinite(y) & (y > 0) & np.isfinite(n100) & (n100 > 0)
    return pd.DataFrame({"time": t[ok], "year": t.year[ok], "Nd": y[ok], "N100": n100[ok], "Ntot": ntot[ok]})


def periods(df, s):
    """Label each hour by year; hours in the site's drop_range get their own label when the year also has kept hours
    (e.g. Norunda "2025 Jan-Jun" left out, "2025" kept). Returns labels in time order and the dropped flag."""
    dropped = df.year.isin(s["drop"]).to_numpy().copy()
    if s.get("drop_range"):
        t0, t1 = (pd.Timestamp(x) for x in s["drop_range"])
        dropped |= ((df.time >= t0) & (df.time < t1 + pd.Timedelta(days=1))).to_numpy()
    lab = df.year.astype(str).to_numpy(dtype=object)
    for y in np.unique(df.year):
        iy = (df.year == y).to_numpy()
        if dropped[iy].any() and not dropped[iy].all():
            sub = df.time[iy & dropped]
            lab[iy & dropped] = f"{y} {sub.min():%b}-{sub.max():%b}"
    return lab, dropped


def binned(x, y, nbins=8):
    if len(x) < 20:
        return None
    q = np.quantile(np.log10(x), np.linspace(0, 1, nbins + 1))
    i = np.clip(np.digitize(np.log10(x), q[1:-1]), 0, nbins - 1)
    rows = [(np.median(x[i == k]), *np.percentile(y[i == k], [25, 50, 75])) for k in range(nbins) if (i == k).sum() >= 5]
    return np.array(rows) if rows else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--min-hours", type=int, default=10)
    ap.add_argument("--out", default=None, help="default figures/synthesis/year_exclusions[_n<dcut>].png")
    ap.add_argument("--dcut", type=float, default=100,
                    help="cutoff diameter for the aerosol number in (a) and (b), nm (e.g. 50 where Aitken particles activate)")
    ap.add_argument("--sites", nargs="+", default=None, help="labels from SITES (default all)")
    a = ap.parse_args()
    tag = "" if a.dcut == 100 else f"_n{a.dcut:g}"
    a.out = a.out or f"figures/synthesis/year_exclusions{tag}.png"
    nlab = f"N(>{a.dcut:g} nm)"
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 300})
    sites = [s for s in SITES if os.path.exists(s["file"])
             and (a.sites is None or s["label"] in a.sites or s["label"].replace("ä", "a") in a.sites)]
    for s in SITES:
        if s not in sites and not os.path.exists(s["file"]):
            print(f"missing {s['file']}: {s['label']} skipped")
    fig = plt.figure(figsize=(7.2, 2.7 * len(sites)), layout="constrained")
    subs = np.atleast_1d(fig.subfigures(len(sites), 1, hspace=0.04))
    axs = np.array([sf.subplots(1, 3, gridspec_kw={"width_ratios": [1.2, 1, 0.85]}) for sf in subs])
    rows, few = [], []
    logfmt = FuncFormatter(lambda v, _: f"{v:g}")
    for r, s in enumerate(sites):
        df = load(s["file"], a.dcut)
        df["period"], df["dropped"] = periods(df, s)
        order = list(dict.fromkeys(df.sort_values("time").period))
        g = df.groupby("period", sort=False)
        per = pd.DataFrame({"hours": g.size(), "ratio_med": g.apply(lambda x: np.median(x.Nd / x.N100)),
                            "ratio_q25": g.apply(lambda x: np.percentile(x.Nd / x.N100, 25)),
                            "ratio_q75": g.apply(lambda x: np.percentile(x.Nd / x.N100, 75)),
                            "nd_over_ntot": g.apply(lambda x: np.mean(x.Nd[np.isfinite(x.Ntot)] > x.Ntot[np.isfinite(x.Ntot)])
                                                    if np.isfinite(x.Ntot).any() else np.nan)})
        per = per.reindex(order)
        per["dropped"] = df.groupby("period").dropped.any().reindex(order).to_numpy()
        for yr, p in per.iterrows():
            rows.append(dict(site=s["label"], year=yr, **p.to_dict()))
        few += [f"{s['label']} {yr} ({int(p.hours)} h)" for yr, p in per.iterrows() if p.hours < a.min_hours]
        per = per[per.hours >= a.min_hours]
        x = np.arange(len(per))
        cols = [DROP if d else KEPT for d in per.dropped]

        # (a) ratio per year
        ax = axs[r, 0]
        ax.vlines(x, per.ratio_q25, per.ratio_q75, colors=cols, lw=2.2, alpha=0.5)
        ax.scatter(x, per.ratio_med, c=cols, s=26, zorder=3, edgecolors="k", linewidths=0.4)
        ax.axhline(1, color="0.6", lw=0.8, ls=":")
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
        ax.yaxis.set_major_formatter(logfmt)
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_xticks(x, [f"{yr} ({int(h)} h)" for yr, h in zip(per.index, per.hours)], rotation=90)
        ax.set_ylabel(f"Nd / {nlab}")
        subs[r].suptitle(f"{s['label']}: {s['why']}", x=0.01, ha="left", fontsize=9)
        ax.margins(x=0.06)

        # (b) Nd vs N100, kept vs dropped
        ax = axs[r, 1]
        bins = []
        for dropped, col, lab in ((False, KEPT, "kept"), (True, DROP, "left out")):
            sub = df[df.dropped == dropped]
            b = binned(sub.N100.to_numpy(), sub.Nd.to_numpy())
            if b is None:
                continue
            bins.append(b)
            ax.fill_between(b[:, 0], b[:, 1], b[:, 3], color=col, alpha=0.2, lw=0)
            ax.plot(b[:, 0], b[:, 2], "o-", color=col, ms=3.5, lw=1.4, label=f"{lab} ({len(sub)} h)")
        drawn = np.concatenate([bb[:, :4].ravel() for bb in bins] + [df.N100.to_numpy()])
        drawn = drawn[np.isfinite(drawn) & (drawn > 0)]
        lim = [max(5, min(np.nanpercentile(drawn, 1), min(bb[:, 1].min() for bb in bins) if bins else np.inf) / 1.5), np.nanpercentile(drawn, 99.5) * 1.5]
        lim[1] = max(lim[1], max(bb[:, 3].max() for bb in bins) * 1.3) if bins else lim[1]
        ax.plot(lim, lim, color="0.6", lw=0.8, ls=":")
        ax.set(xscale="log", yscale="log", xlim=lim, ylim=lim, xlabel=nlab + ", cm$^{-3}$", ylabel="Nd, cm$^{-3}$")
        ax.xaxis.set_major_formatter(logfmt); ax.yaxis.set_major_formatter(logfmt)
        ax.legend(loc="best", handlelength=1.2, fontsize=7)

        # (c) Nd > N_total
        ax = axs[r, 2]
        ax.bar(x, 100 * per.nd_over_ntot, color=cols, width=0.7)
        ax.set_xticks(x, [str(yr) for yr in per.index], rotation=90)
        ax.set_ylim(0, 100)
        ax.set_ylabel("hours with Nd > N$_{tot}$, %")
    for r in range(len(sites)):
        for c, letter in enumerate("abc"):
            axs[r, c].text(-0.02, 1.03, f"{letter}{r + 1}", transform=axs[r, c].transAxes,
                           fontweight="bold", fontsize=10, va="bottom", ha="right")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    fig.savefig(a.out, bbox_inches="tight")
    pd.DataFrame(rows).to_csv(f"results/year_exclusions{tag}.csv", index=False, float_format="%.3f")
    print(f"Saved {a.out} and results/year_exclusions{tag}.csv")
    if few:
        print(f"Years with < {a.min_hours} h not drawn in (a) and (c): {', '.join(few)}")


if __name__ == "__main__":
    main()
