#!/usr/bin/env python
"""Per-year consistency of Cloudnet Nd against the surface aerosol, for every Cloudnet build.

    python cloudnet_year_check.py                 # all results/**/*cloudnet*.nc builds
    python cloudnet_year_check.py --min-hours 30

Why: at Mace Head the 2020-21 Cloudnet Nd was ~4.7x higher than in 2008-12 for the same N(>100 nm), and at Hyytiala
the 2014 days ~2-4x higher than 2018-25 at every N(>100) bin; both traced to the Cloudnet input data of those years,
not to the processing. The same can hide in any Cloudnet entry, so for each build and year (same screens as the
quicklook: cloud_frac >= 0.5, base <= 2000 m, top <= 3000 m) this lists hours, days, median Nd, N(>100), N_total and
  ratio        median of hourly Nd / N(>100 nm)
  rel          ratio / the build's median ratio over all its years (an outlying year)
  nd_over_ntot share of hours with Nd > N_total (droplets cannot outnumber all particles: retrieval or matching error)
Flags: rel outside [1/2, 2], ratio > 2 (Nd well above N(>100) for the whole year), nd_over_ntot > 0.2.
A flag is a reason to look, not proof: a year can differ for real (e.g. a different season mix); compare at the same
N(>100) as done for Hyytiala before excluding it. Builds used in the synthesis (plot_s_at_ddelta.SOURCES) are marked *.
Writes results/cloudnet_year_check.csv and figures/synthesis/cloudnet_year_check.png.
"""
import argparse
import glob
import os
import re
import sys
import warnings

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_s_at_ddelta import SKIP, SOURCES  # noqa: E402

warnings.filterwarnings("ignore", message="Mean of empty slice|All-NaN slice")


def in_synthesis(nc):
    csv = nc[:-3].replace("\\", "/") + "_quicklook.csv"
    if any(re.search(s, csv) for s in SKIP):
        return False
    return any(re.search(s[0], csv) and s[3] == "Cloudnet" and s[4] != "parked" for s in SOURCES)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--min-hours", type=int, default=20, help="years with fewer screened hours are listed but not flagged")
    ap.add_argument("--out", default="results/cloudnet_year_check.csv")
    a = ap.parse_args()
    rows = []
    for nc in sorted(glob.glob("results/**/*cloudnet*.nc", recursive=True)):
        p = nc.replace("\\", "/")
        if re.search(r"pnsd_cache|_median|_orig|pilot_", p):
            continue
        try:
            ds = xr.open_dataset(nc)
        except Exception:
            continue
        if not {"CDNC", "CCN", "cloud_frac"} <= set(ds.variables):
            continue
        t = pd.DatetimeIndex(ds.time.values)
        m = ds.cloud_frac.values >= 0.5
        if "cloud_base_height" in ds:
            m &= ds.cloud_base_height.values <= 2000
        if "cloud_top_height" in ds:
            m &= ds.cloud_top_height.values <= 3000
        d = ds.diameter.values
        n100 = ds.CCN.values[:, int(np.argmin(np.abs(d - 100)))]
        y = ds.CDNC.values
        ntot = ds.N_tot.values if "N_tot" in ds else np.full(len(t), np.nan)
        ok = m & np.isfinite(y) & (y > 0) & np.isfinite(n100) & (n100 > 0)
        if ok.sum() < a.min_hours:
            continue
        r = y / n100
        site_ratio = np.nanmedian(r[ok])
        star = in_synthesis(p)
        for yr in sorted(set(t[ok].year)):
            k = ok & (t.year == yr)
            ratio = np.nanmedian(r[k])
            nt = np.isfinite(ntot[k])
            over = float(np.mean(y[k][nt] > ntot[k][nt])) if nt.any() else np.nan
            flags = []
            if k.sum() >= a.min_hours:
                if not 0.5 <= ratio / site_ratio <= 2:
                    flags.append("rel")
                if ratio > 2:
                    flags.append("ratio>2")
                if over > 0.2:
                    flags.append("Nd>Ntot")
            rows.append(dict(build=p, synthesis="*" if star else "", year=yr, hours=int(k.sum()),
                             days=t[k].normalize().nunique(), Nd=np.nanmedian(y[k]), N100=np.nanmedian(n100[k]),
                             Ntot=np.nanmedian(ntot[k]), ratio=ratio, rel=ratio / site_ratio, nd_over_ntot=over,
                             flags=",".join(flags)))
    if not rows:
        sys.exit("No Cloudnet builds found under results/.")
    t = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    t.to_csv(a.out, index=False, float_format="%.3f")
    with pd.option_context("display.width", 250, "display.max_rows", 500, "display.max_colwidth", 60):
        for b, g in t.groupby("build", sort=False):
            print(f"\n{g.synthesis.iloc[0] or ' '} {b}")
            print(g[["year", "hours", "days", "Nd", "N100", "Ntot", "ratio", "rel", "nd_over_ntot", "flags"]]
                  .to_string(index=False, float_format=lambda v: f"{v:8.2f}" if abs(v) < 10 else f"{v:8.0f}"))
    f = t[(t["flags"] != "") & (t.synthesis == "*")]
    print("\nFlagged years in builds used by the synthesis:" if len(f) else "\nNo flagged years in builds used by the synthesis.")
    if len(f):
        print(f[["build", "year", "hours", "ratio", "rel", "nd_over_ntot", "flags"]].to_string(index=False))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = t[t.synthesis == "*"]
    builds = list(dict.fromkeys(s.build))
    if builds:
        fig, ax = plt.subplots(figsize=(10, 0.38 * len(builds) + 1.5))
        for i, b in enumerate(builds):
            g = s[s.build == b]
            ax.scatter(g.year, [i] * len(g), s=np.clip(g.hours, 5, 400), c=np.log2(g.ratio.clip(1 / 8, 8)),
                       cmap="RdBu_r", vmin=-3, vmax=3, edgecolors=["k" if f else "none" for f in g["flags"]], linewidths=1.2)
        ax.set_yticks(range(len(builds)), [os.path.basename(b)[:-3] for b in builds], fontsize=8)
        ax.set_xlabel("year")
        ax.set_title("Cloudnet Nd / N(>100 nm) per year (colour: log2 ratio, 0 = equal; size: hours; black edge: flagged)",
                     fontsize=9)
        sm = plt.cm.ScalarMappable(cmap="RdBu_r", norm=plt.Normalize(-3, 3))
        fig.colorbar(sm, ax=ax, label="log2(Nd / N(>100))", pad=0.01)
        fig.tight_layout()
        os.makedirs("figures/synthesis", exist_ok=True)
        fig.savefig("figures/synthesis/cloudnet_year_check.png", dpi=150)
        print("Saved figures/synthesis/cloudnet_year_check.png")
    print(f"Wrote {a.out}")


if __name__ == "__main__":
    main()
