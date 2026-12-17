#!/usr/bin/env python
"""Histograms of the hourly droplet number (Nd) of every source on the site-review pages, one panel per source.

Sources and screens are exactly those of site_review.py (--all-methods: Cloudnet, ground NDROP, ground in situ and
ship; parked builds included unless --no-parked), so each panel shows the hours that enter that source's S(D):
cloud_frac >= --min-cf, cloud base <= 2000 m, cloud top <= 3000 m, and Nd error / Nd <= 0.5 for NDROP.
Panels are sorted by median Nd and coloured by method; the title gives the quality rating, hours and median.
Cloudnet profiles are capped at 1-3000 cm-3 before hourly averaging, so hourly Cloudnet Nd cannot exceed 3000.

    python nd_by_site.py                       # -> figures/nd_by_site.png and results/nd_by_site.csv
    python nd_by_site.py --no-parked --sites Hyytiala Pallas
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from site_review import sources_by_site, load  # noqa: E402

METHOD_COL = {"Cloudnet": "#1b6ca8", "Ground NDROP": "#d95f02", "Ground in situ": "#1b9e77", "Ship in situ": "#7570b3"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sites", nargs="*", default=None)
    ap.add_argument("--no-parked", action="store_true")
    ap.add_argument("--min-cf", type=float, default=0.5)
    ap.add_argument("--ncols", type=int, default=5)
    ap.add_argument("--out", default="figures/nd_by_site.png")
    ap.add_argument("--csv", default="results/nd_by_site.csv")
    a = ap.parse_args()
    rows, data = [], []
    for site, srcs in sorted(sources_by_site(a.sites, all_methods=True).items()):
        for s in srcs:
            if a.no_parked and s["quality"] == "parked":
                continue
            d = load(s, a.min_cf)
            if d is None:
                print(f"  {s['label']}: fewer than 20 hours pass the screens")
                continue
            y = d["y_all"][d["m"]]
            y = y[np.isfinite(y) & (y > 0)]
            t = pd.DatetimeIndex(d["times"][d["m"]])
            q = np.percentile(y, [10, 25, 50, 75, 90])
            rows.append(dict(label=s["label"], site=site, method=s["method"], quality=s["quality"], hours=len(y),
                             days=t.normalize().nunique(), years=f"{t.min():%Y}-{t.max():%Y}",
                             p10=q[0], p25=q[1], median=q[2], p75=q[3], p90=q[4], max=float(y.max()), file=s["nc"]))
            data.append((s, y))
            print(f"{s['label']:28s} {s['method']:14s} {s['quality']:10s} {len(y):5d} h  median {q[2]:7.1f}  "
                  f"10-90% {q[0]:.0f}-{q[4]:.0f}  max {y.max():.0f}")
    if not rows:
        raise SystemExit("no source passes the screens")
    tab = pd.DataFrame(rows).sort_values("median").reset_index(drop=True)
    os.makedirs(os.path.dirname(a.csv) or ".", exist_ok=True)
    tab.round(1).to_csv(a.csv, index=False)
    order = np.argsort([np.median(y) for _, y in data])
    allv = np.concatenate([y for _, y in data])
    lo, hi = max(1.0, np.percentile(allv, 0.1)), np.percentile(allv, 99.9) * 1.2
    bins = np.logspace(np.log10(lo), np.log10(hi), 41)
    n = len(data)
    nc = min(a.ncols, n)
    nr = int(np.ceil(n / nc))
    plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False})
    fig, axs = plt.subplots(nr, nc, figsize=(7.2, 1.35 * nr + 0.6), sharex=True, squeeze=False)
    for k, i in enumerate(order):
        s, y = data[i]
        ax = axs.flat[k]
        col = METHOD_COL.get(s["method"], "0.3")
        ax.hist(y, bins=bins, weights=np.full(len(y), 1 / len(y)), histtype="stepfilled", color=col, alpha=0.35, lw=0)
        ax.hist(y, bins=bins, weights=np.full(len(y), 1 / len(y)), histtype="step", color=col, lw=1.0)
        ax.axvline(np.median(y), color=col, lw=1.0, ls="--")
        ax.set_xscale("log")
        ax.set_yticks([])
        ax.set_ylim(top=ax.get_ylim()[1] * 1.7)              # room for the label above the peak
        ax.set_title(f"{s['label']}", fontsize=7, loc="left", pad=2)
        ax.text(0.98, 0.95, f"{s['quality']}\n{len(y)} h\nmedian {np.median(y):.0f}", transform=ax.transAxes,
                ha="right", va="top", fontsize=6, color="0.25")
    for ax in axs.flat[n:]:
        ax.set_visible(False)
    for c in range(nc):                                         # x labels on the lowest panel of each column
        last = max(r for r in range(nr) if r * nc + c < n)
        axs[last, c].tick_params(labelbottom=True)
        axs[last, c].set_xlabel("hourly Nd (cm$^{-3}$)")
    handles = [plt.Line2D([], [], color=c, lw=4, alpha=0.6) for c in METHOD_COL.values()]
    fig.legend(handles, list(METHOD_COL), loc="upper center", ncol=4, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.35 / (1.35 * nr + 0.6)))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    fig.savefig(a.out, dpi=200)
    print(f"Saved {a.out} ({n} sources) and {a.csv}")


if __name__ == "__main__":
    main()
