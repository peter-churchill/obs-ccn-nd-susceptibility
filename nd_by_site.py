#!/usr/bin/env python
"""Hourly droplet number (Nd) of every source on the site-review pages: a box per source (default, like the aircraft
overview: every hour as a faint point, box = 25-75 %, whiskers = 10-90 %, tick = median, grouped by regime and sorted by
median, parked sources grey), or one histogram panel per source (--style hist).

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

import xarray as xr  # noqa: E402

from arm_ena_nd_pnsd import _base_mask  # noqa: E402
from site_review import sources_by_site, screens  # noqa: E402

REGIME_COL = {"Marine": "#1f77b4", "Arctic": "#9467bd", "Boreal": "#2ca02c", "Continental": "#d62728", "parked": "0.55"}
REGIME_ORDER = ["Marine", "Arctic", "Boreal", "Continental", "parked"]
METHOD_SHORT = {"Cloudnet": "Cloudnet", "Ground NDROP": "NDROP", "Ground in situ": "in situ", "Ship in situ": "ship"}
METHOD_COL = {"Cloudnet": "#1b6ca8", "Ground NDROP": "#d95f02", "Ground in situ": "#1b9e77", "Ship in situ": "#7570b3"}


def load(src, min_cf, min_hours):
    """Screened hours of one build, as site_review.load but with a lower minimum."""
    with xr.open_dataset(src["nc"]) as ds:
        base, cf, _ = _base_mask(ds, screens(src))
        m = base & (cf >= min_cf)
        d = dict(y_all=ds["CDNC"].values, times=ds.time.values, m=m)
    return d if m.sum() >= min_hours else None


def box_figure(data, out):
    groups = {}
    for s, y, t in data:
        g = "parked" if s["quality"] == "parked" else s["regime"]
        groups.setdefault(g, []).append((s, y, t))
    rows = []
    for g in [r for r in REGIME_ORDER if r in groups] + [r for r in groups if r not in REGIME_ORDER]:
        rows += [(g, *x) for x in sorted(groups[g], key=lambda x: -np.median(x[1]))]
    n = len(rows)
    rng = np.random.default_rng(0)
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(7.4, 0.27 * n + 1.3))
    for k, (g, s, y, t) in enumerate(rows):
        yk = n - 1 - k
        col = REGIME_COL.get(g, "0.3")
        ax.scatter(y, yk + rng.uniform(-0.28, 0.28, len(y)), s=3, color=col, alpha=min(0.5, 60 / len(y) + 0.08), lw=0)
        p10, p25, p50, p75, p90 = np.percentile(y, [10, 25, 50, 75, 90])
        ax.add_patch(plt.Rectangle((p25, yk - 0.22), p75 - p25, 0.44, fill=False, ec="k", lw=0.9))
        ax.plot([p10, p25], [yk, yk], "k-", lw=0.8)
        ax.plot([p75, p90], [yk, yk], "k-", lw=0.8)
        ax.plot([p50, p50], [yk - 0.3, yk + 0.3], "k-", lw=2.0)
        days = pd.DatetimeIndex(t).normalize().nunique()
        ax.text(1.01, yk, f"{METHOD_SHORT.get(s['method'], s['method'])}", transform=ax.get_yaxis_transform(),
                va="center", fontsize=7, color="0.35")
        ax.text(1.15, yk, f"{len(y)} / {days}", transform=ax.get_yaxis_transform(), va="center", fontsize=7)
        ax.text(1.33, yk, f"{p50:.0f}", transform=ax.get_yaxis_transform(), va="center", fontsize=7)
    for k in range(1, n):
        if rows[k][0] != rows[k - 1][0]:
            ax.axhline(n - k - 0.5, color="0.75", lw=0.8)
    q = {"robust": "", "moderate": ""}
    ax.set_yticks(range(n), [f"{s['label']}" + (f" ({s['quality']})" if q.get(s["quality"]) is None and g != "parked" else "")
                             for g, s, _, _ in rows][::-1])
    ax.set_ylim(-0.7, n - 0.3)
    ax.set_xscale("log")
    ax.grid(axis="x", color="0.92", lw=0.6)
    ax.set_xlabel("hourly in-cloud droplet number, N$_d$ (cm$^{-3}$)")
    for x, lab in ((1.01, "method"), (1.15, "hours / days"), (1.33, "median")):
        ax.text(x, n - 0.2, lab, transform=ax.get_yaxis_transform(), fontsize=7, color="0.35", va="bottom")
    hs = [plt.Line2D([], [], marker="o", ls="", color=REGIME_COL[r], ms=5) for r in REGIME_ORDER if r in groups]
    ax.legend(hs, [r if r != "parked" else "parked (not in synthesis)" for r in REGIME_ORDER if r in groups],
              loc="upper center", bbox_to_anchor=(0.5, -0.75 / (0.27 * n)), ncol=5, fontsize=7, frameon=False)
    ax.set_title("Hourly droplet number by ground and ship source (box 25-75 %, whiskers 10-90 %, tick median)",
                 fontsize=8.5, loc="left", pad=16)
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sites", nargs="*", default=None)
    ap.add_argument("--no-parked", action="store_true")
    ap.add_argument("--min-cf", type=float, default=0.5)
    ap.add_argument("--ncols", type=int, default=5)
    ap.add_argument("--style", choices=["box", "hist"], default="box")
    ap.add_argument("--min-hours", type=int, default=10, help="sources with fewer screened hours are left out")
    ap.add_argument("--out", default="figures/nd_by_site.png")
    ap.add_argument("--csv", default="results/nd_by_site.csv")
    a = ap.parse_args()
    rows, data = [], []
    for site, srcs in sorted(sources_by_site(a.sites, all_methods=True).items()):
        for s in srcs:
            if a.no_parked and s["quality"] == "parked":
                continue
            d = load(s, a.min_cf, a.min_hours)
            if d is None:
                print(f"  {s['label']}: fewer than {a.min_hours} hours pass the screens")
                continue
            y = d["y_all"][d["m"]]
            y = y[np.isfinite(y) & (y > 0)]
            t = pd.DatetimeIndex(d["times"][d["m"]])
            q = np.percentile(y, [10, 25, 50, 75, 90])
            rows.append(dict(label=s["label"], site=site, method=s["method"], quality=s["quality"], hours=len(y),
                             days=t.normalize().nunique(), years=f"{t.min():%Y}-{t.max():%Y}",
                             p10=q[0], p25=q[1], median=q[2], p75=q[3], p90=q[4], max=float(y.max()), file=s["nc"]))
            data.append((s, y, t.values))
            print(f"{s['label']:28s} {s['method']:14s} {s['quality']:10s} {len(y):5d} h  median {q[2]:7.1f}  "
                  f"10-90% {q[0]:.0f}-{q[4]:.0f}  max {y.max():.0f}")
    if not rows:
        raise SystemExit("no source passes the screens")
    tab = pd.DataFrame(rows).sort_values("median").reset_index(drop=True)
    os.makedirs(os.path.dirname(a.csv) or ".", exist_ok=True)
    tab.round(1).to_csv(a.csv, index=False)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    if a.style == "box":
        box_figure(data, a.out)
        print(f"Saved {a.out} ({len(data)} sources) and {a.csv}")
        return
    order = np.argsort([np.median(y) for _, y, _ in data])
    allv = np.concatenate([y for _, y, _ in data])
    lo, hi = max(1.0, np.percentile(allv, 0.1)), np.percentile(allv, 99.9) * 1.2
    bins = np.logspace(np.log10(lo), np.log10(hi), 41)
    n = len(data)
    nc = min(a.ncols, n)
    nr = int(np.ceil(n / nc))
    plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False})
    fig, axs = plt.subplots(nr, nc, figsize=(7.2, 1.35 * nr + 0.6), sharex=True, squeeze=False)
    for k, i in enumerate(order):
        s, y, _ = data[i]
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
