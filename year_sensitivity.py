#!/usr/bin/env python
"""How much do the left-out Cloudnet years move S(100 nm) and D_Delta? One quicklook per year selection.

    python -u year_sensitivity.py                         # all three sites in plot_year_exclusions.SITES
    python -u year_sensitivity.py --sites Hyytiälä        # one site
    python -u year_sensitivity.py --n-boot 100            # quicker, wider CIs

Per site, from the build that still holds every year, the standard quicklook (arm_ena_nd_pnsd.py quicklook with the
Cloudnet screens: cloud_frac >= 0.5, base <= 2000 m, top <= 3000 m) is run on:
  - all years
  - the synthesis choice (the site's drop list)
  - the synthesis choice minus each further year in turn, and plus each left-out year put back in turn
  - every year left out one at a time from all years (leave-one-year-out)
Writes results/year_sensitivity.csv and figures/synthesis/year_sensitivity.png (S(100 nm) and D_Delta with their
day-block bootstrap 95 % intervals, one row of panels per site). The subset files are temporary.
"""
import argparse
import os
import re
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from plot_year_exclusions import SITES, KEPT, DROP

QL = ["--min-cloud-frac", "0.5", "--max-cloud-base", "2000", "--max-cloud-top", "3000"]
NUM = r"(-?[\d.]+|nan)"


def quicklook(ds, years_out, tmpdir, n_boot, drop_range=None):
    """Run the quicklook on ds without years_out (years, and "period" for the site's drop_range); return hours, days,
    S, S CI, D_Delta, D_Delta CI."""
    t = pd.DatetimeIndex(ds.time.values)
    keep = ~t.year.isin([y for y in years_out if y != "period"])
    if "period" in years_out and drop_range:
        t0, t1 = (pd.Timestamp(x) for x in drop_range)
        keep &= ~((t >= t0) & (t < t1 + pd.Timedelta(days=1)))
    path = os.path.join(tmpdir, "subset.nc")
    ds.isel(time=keep.nonzero()[0]).to_netcdf(path)
    out = subprocess.run([sys.executable, "-u", "arm_ena_nd_pnsd.py", "quicklook", path, *QL, "--n-boot", str(n_boot)],
                         capture_output=True, text=True, errors="replace").stdout
    r = dict(hours=np.nan, days=np.nan, S=np.nan, S_lo=np.nan, S_hi=np.nan, DD=np.nan, DD_lo=np.nan, DD_hi=np.nan)
    m = re.search(r"Using cloud_frac >= [\d.]+: (\d+) hours on (\d+) days", out)
    if m:
        r.update(hours=int(m[1]), days=int(m[2]))
    m = re.search(rf"S\(100 nm\) = {NUM}\s+95% CI \[{NUM}, {NUM}\]", out)
    if m:
        r.update(S=float(m[1]), S_lo=float(m[2]), S_hi=float(m[3]))
    m = re.search(rf"D_Delta = {NUM} nm\s+95% CI \[{NUM}, {NUM}\]", out)
    if m:
        r.update(DD=float(m[1]), DD_lo=float(m[2]), DD_hi=float(m[3]))
    if not np.isfinite(r["S"]):
        print("   quicklook gave no S; last lines:\n   " + "\n   ".join(out.strip().splitlines()[-4:]))
    for f in os.listdir(tmpdir):
        os.remove(os.path.join(tmpdir, f))
    return r


def selections(years, drop):
    """(label, years left out, kind) in plotting order."""
    drop = [y for y in drop if y in years or y == "period"]
    nm = lambda y: "fault period" if y == "period" else str(y)
    sel = [("all years", (), "all"), ("synthesis: −" + ", ".join(map(nm, drop)), tuple(drop), "choice")]
    for y in drop:
        sel.append((f"synthesis, {nm(y)} put back", tuple(d for d in drop if d != y), "putback"))
    for y in years:
        if y not in drop:
            sel.append((f"synthesis, also −{y}", tuple(drop) + (y,), "extra"))
    for y in years:
        sel.append((f"all years −{y}", (y,), "loyo"))
    seen, uniq = set(), []
    for lab, out, kind in sel:              # e.g. "2014 put back" and "all years -2022" are the same selection
        if frozenset(out) not in seen:
            seen.add(frozenset(out))
            uniq.append((lab, out, kind))
    return uniq


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sites", nargs="+", default=None, help="labels from plot_year_exclusions.SITES (default all)")
    ap.add_argument("--n-boot", type=int, default=300)
    ap.add_argument("--out", default="figures/synthesis/year_sensitivity.png")
    a = ap.parse_args()
    sites = [s for s in SITES if a.sites is None or s["label"] in a.sites or s["label"].replace("ä", "a") in a.sites]
    rows = []
    with tempfile.TemporaryDirectory(dir="results") as tmp:
        for s in sites:
            if not os.path.exists(s["file"]):
                print(f"missing {s['file']}: {s['label']} skipped")
                continue
            ds = xr.open_dataset(s["file"]).load()
            ds.close()
            years = sorted(set(pd.DatetimeIndex(ds.time.values).year))
            print(f"\n{s['label']} ({s['file']}), years {years}")
            print(f"  {'selection':32s} hours  days  S(100 nm) [95% CI]      D_Delta, nm [95% CI]")
            rng = s.get("drop_range")
            drop = list(s["drop"]) + (["period"] if rng else [])
            if rng:
                print(f"  'period' = {rng[0]} to {rng[1]}")
            for label, out, kind in selections(years, drop):
                r = quicklook(ds, out, tmp, a.n_boot, rng)
                rows.append(dict(site=s["label"], selection=label, kind=kind, years_out=",".join(map(str, out)), **r))
                print(f"  {label:32s} {r['hours']:5.0f} {r['days']:5.0f}  {r['S']:5.2f} [{r['S_lo']:.2f}, {r['S_hi']:.2f}]"
                      f"     {r['DD']:5.0f} [{r['DD_lo']:.0f}, {r['DD_hi']:.0f}]", flush=True)
    if not rows:
        sys.exit("nothing to do")
    df = pd.DataFrame(rows)
    df.to_csv("results/year_sensitivity.csv", index=False, float_format="%.4g")
    plot(df, a.out)
    print(f"\nSaved results/year_sensitivity.csv and {a.out}")


def plot(df, out):
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300})
    sites = list(dict.fromkeys(df.site))
    nmax = df.groupby("site").size().max()
    fig = plt.figure(figsize=(7.2, max(2.2, 0.17 * nmax + 0.9) * len(sites)), layout="constrained")
    subs = np.atleast_1d(fig.subfigures(len(sites), 1, hspace=0.04))
    colour = dict(all="0.35", choice=KEPT, putback=DROP, extra="0.6", loyo="0.6")
    for r, (sf, site) in enumerate(zip(subs, sites)):
        d = df[df.site == site].reset_index(drop=True)
        y = np.arange(len(d))[::-1]
        axs = sf.subplots(1, 2, sharey=True)
        for ax, (v, lo, hi, xl) in zip(axs, (("S", "S_lo", "S_hi", "S(100 nm)"), ("DD", "DD_lo", "DD_hi", "D$_\\Delta$, nm"))):
            ref = d.loc[d.kind == "choice", [lo, hi]].iloc[0]
            if np.isfinite(ref).all():
                ax.axvspan(ref[lo], ref[hi], color=KEPT, alpha=0.12, lw=0)
            for i, row in d.iterrows():
                c = colour[row.kind]
                ax.plot([row[lo], row[hi]], [y[i]] * 2, color=c, lw=1.6, alpha=0.7)
                ax.plot(row[v], y[i], "o", color=c, ms=4.5, mec="k" if row.kind == "choice" else c, mew=0.5)
            ax.set_xlabel(xl)
            if not np.isfinite(d[v]).any():
                ax.text(0.5, 0.5, "no zero crossing in range", transform=ax.transAxes, ha="center", color="0.4", fontsize=8)
                ax.set_xticks([])
        axs[0].set_yticks(y, [f"{s} ({h:.0f} h)" for s, h in zip(d.selection, d.hours)])
        axs[1].tick_params(labelleft=False)
        sf.suptitle(f"{site}: shading = 95 % interval of the synthesis choice; orange = a left-out year put back",
                    x=0.01, ha="left", fontsize=9)
        for c, ax in enumerate(axs):
            ax.text(-0.02, 1.02, f"{'ab'[c]}{r + 1}", transform=ax.transAxes, fontweight="bold", fontsize=10,
                    ha="right", va="bottom")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    fig.savefig(out, bbox_inches="tight")


if __name__ == "__main__":
    main()
