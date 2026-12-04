#!/usr/bin/env python
"""Can NDROP and Cloudnet droplet number be joined into one longer series for the susceptibility?

    python -u nd_combine.py                    # every pair in nd_harmonize.PAIRS whose files exist
    python -u nd_combine.py --pairs SGP        # one site
    python -u nd_combine.py --prefer cloudnet  # where both pass, use Cloudnet (default NDROP)

Per site:
  1. Calibration overlap, with relaxed screens so there are enough hours: both retrievals with cloud_frac >= --cf-cal
     (0.5), Cloudnet cloud base <= 2000 m and top <= 3000 m, no NDROP error screen. Gives the Cloudnet/NDROP ratio k
     (median), its day-block bootstrap interval, and the ratio per year (is it stable?).
  2. Combined series: every hour that passes the usual synthesis screens of either retrieval (NDROP: cloud_frac >= 0.8
     and Nd error/Nd <= 0.5; Cloudnet: cloud_frac >= 0.5, base <= 2000 m, top <= 3000 m). An hour where both pass
     takes the --prefer retrieval. Cloudnet hours are divided by k ("calibrated") or not ("raw"). The aerosol is
     N(>D) from the NDROP build (the ARM instrument) wherever it has data, else from the Cloudnet build.
  3. The standard quicklook on: NDROP alone, Cloudnet alone, combined raw, combined calibrated.
A constant factor between the retrievals does not change S within one retrieval, but in a combined series it does
if the two cover different aerosol (different years or seasons), and it moves D_Delta. If "combined calibrated"
agrees with NDROP alone within the intervals and has many more hours, combining is worth it.
Writes results/nd_combine.csv, results/<site>/<pair name>_ndrop_cloudnet_combined.nc (calibrated, same layout as the
other builds, so it can go into the synthesis) and figures/synthesis/nd_combine.png.
"""
import argparse
import os
import sys
import tempfile

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

from nd_harmonize import PAIRS, screened, quicklook

COL = {"NDROP": "#3B6FB6", "Cloudnet": "#E07B00"}
RUNS = ["NDROP alone", "Cloudnet alone", "combined, raw", "combined, calibrated"]


def boot_ratio(t, r, n=500, seed=0):
    days = t.normalize()
    ud = np.unique(days)
    idx = {d: np.nonzero(days == d)[0] for d in ud}
    rng = np.random.default_rng(seed)
    out = [np.median(r[np.concatenate([idx[d] for d in rng.choice(ud, len(ud))])]) for _ in range(n)]
    return np.percentile(out, [2.5, 97.5])


def as_build(t, y, ccn, diam, src):
    return xr.Dataset({"CDNC": ("time", y), "CCN": (("time", "radius"), ccn), "cloud_frac": ("time", np.ones(len(t))),
                       "nd_source": ("time", np.array(src, dtype="U8"))},
                      coords={"time": t, "diameter": ("radius", diam)})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", nargs="+", default=None)
    ap.add_argument("--prefer", choices=["ndrop", "cloudnet"], default="ndrop")
    ap.add_argument("--cf-cal", type=float, default=0.5)
    ap.add_argument("--min-cal-hours", type=int, default=30)
    ap.add_argument("--n-boot", type=int, default=300)
    a = ap.parse_args()
    rows, years = [], []
    with tempfile.TemporaryDirectory(dir="results") as tmp:
        for name, f_nd, f_cn in PAIRS:
            if a.pairs and not any(name.lower().startswith(p.lower()) for p in a.pairs):
                continue
            missing = [f for f in (f_nd, f_cn) if not os.path.exists(f)]
            if missing:
                print(f"{name}: missing {', '.join(missing)}; skipped")
                continue
            print(f"\n=== {name}")
            # 1. calibration overlap, relaxed screens
            nd_c = screened(f_nd, a.cf_cal)
            cn_c = screened(f_cn, a.cf_cal, max_base=2000, max_top=3000)
            com = nd_c.time.to_index().intersection(cn_c.time.to_index())
            k, k_ci, n_cal = np.nan, (np.nan, np.nan), len(com)
            if n_cal >= a.min_cal_hours:
                r = cn_c.CDNC.sel(time=com).values / nd_c.CDNC.sel(time=com).values
                k, k_ci = float(np.median(r)), boot_ratio(com, r)
                per = pd.Series(r, index=com).groupby(com.year).agg(["median", "size"])
                print(f"  calibration: {n_cal} h on {len(set(com.normalize()))} days, Cloudnet/NDROP k = {k:.2f} "
                      f"[{k_ci[0]:.2f}, {k_ci[1]:.2f}]")
                print("  k per year: " + "  ".join(f"{y}: {m:.2f} ({int(n)} h)" for y, (m, n) in per.iterrows()))
            else:
                print(f"  calibration: only {n_cal} common hours (cloud_frac >= {a.cf_cal}); combined series raw only")
            # 2. combined series from the synthesis screens
            nd = screened(f_nd, 0.8, rel_err=0.5)
            cn = screened(f_cn, 0.5, max_base=2000, max_top=3000)
            full = xr.open_dataset(f_nd).load()
            full.close()
            ft = pd.DatetimeIndex(full.time.values).round("h")
            full = full.isel(time=np.nonzero(~ft.duplicated())[0]).assign_coords(time=ft[~ft.duplicated()])
            diam = nd.diameter.values
            if not np.allclose(diam, cn.diameter.values):
                sys.exit(f"{name}: the two builds have different diameter grids")
            t_nd, t_cn = nd.time.to_index(), cn.time.to_index()
            both = t_nd.intersection(t_cn)
            if a.prefer == "ndrop":
                t_cn_use = t_cn.difference(both)
                t_nd_use = t_nd
            else:
                t_nd_use = t_nd.difference(both)
                t_cn_use = t_cn
            ccn_cn = cn.CCN.sel(time=t_cn_use).values.copy()
            have = t_cn_use.isin(full.time.to_index())
            if have.any():
                fc = full.CCN.sel(time=t_cn_use[have]).values
                ok = np.isfinite(fc).any(axis=1)
                rows_idx = np.nonzero(have)[0][ok]
                ccn_cn[rows_idx] = fc[ok]
            y_nd = nd.CDNC.sel(time=t_nd_use).values
            y_cn = cn.CDNC.sel(time=t_cn_use).values
            ccn_nd = nd.CCN.sel(time=t_nd_use).values
            print(f"  synthesis screens: NDROP {len(t_nd)} h, Cloudnet {len(t_cn)} h, both {len(both)} h -> "
                  f"combined {len(t_nd_use) + len(t_cn_use)} h ({len(t_nd_use)} NDROP + {len(t_cn_use)} Cloudnet)")
            for src, tt in (("NDROP", t_nd_use), ("Cloudnet", t_cn_use)):
                for yr, n in pd.Series(1, index=tt).groupby(tt.year).size().items():
                    years.append(dict(site=name, source=src, year=yr, hours=n))

            def combo(scale):
                t = t_nd_use.append(t_cn_use)
                y = np.r_[y_nd, y_cn / scale]
                c = np.r_[ccn_nd, ccn_cn]
                src = ["ndrop"] * len(t_nd_use) + ["cloudnet"] * len(t_cn_use)
                o = np.argsort(t.values)
                return as_build(t[o], y[o], c[o], diam, np.array(src)[o])

            runs = {"NDROP alone": as_build(t_nd, nd.CDNC.values, nd.CCN.values, diam, ["ndrop"] * len(t_nd)),
                    "Cloudnet alone": as_build(t_cn, cn.CDNC.values, cn.CCN.values, diam, ["cloudnet"] * len(t_cn)),
                    "combined, raw": combo(1.0)}
            if np.isfinite(k):
                runs["combined, calibrated"] = combo(k)
            for label, ds in runs.items():
                path = os.path.join(tmp, "c.nc")
                ds.to_netcdf(path)
                r = quicklook(path, a.n_boot)
                os.remove(path)
                tt = ds.time.to_index()
                rows.append(dict(site=name, run=label, hours=len(tt), days=len(set(tt.normalize())),
                                 first=tt.min().date(), last=tt.max().date(), k=k, k_lo=k_ci[0], k_hi=k_ci[1],
                                 cal_hours=n_cal, **r))
                print(f"  {label:22s} {len(tt):5d} h {tt.min().year}-{tt.max().year}   S(100) {r['S']:.2f} "
                      f"[{r['S_lo']:.2f}, {r['S_hi']:.2f}]   D_Delta {r['DD']:.0f} [{r['DD_lo']:.0f}, {r['DD_hi']:.0f}] nm",
                      flush=True)
            if "combined, calibrated" in runs:
                slug = "_".join("".join(ch if ch.isalnum() else " " for ch in name.lower()).split())
                out = os.path.join(os.path.dirname(f_nd), f"{slug}_ndrop_cloudnet_combined.nc")
                ds = runs["combined, calibrated"]
                ds.attrs.update(site=name, ndrop_build=f_nd, cloudnet_build=f_cn, cloudnet_over_ndrop=k,
                                note=f"Cloudnet Nd divided by {k:.3f}; {a.prefer} used where both pass")
                ds.to_netcdf(out)
                print(f"  wrote {out}")
    if not rows:
        sys.exit("nothing to combine")
    df = pd.DataFrame(rows)
    df.to_csv("results/nd_combine.csv", index=False, float_format="%.4g")
    plot(df, pd.DataFrame(years), "figures/synthesis/nd_combine.png")
    print("\nSaved results/nd_combine.csv and figures/synthesis/nd_combine.png")


def plot(df, yrs, out):
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "legend.fontsize": 7, "legend.frameon": False, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.dpi": 300})
    sites = list(dict.fromkeys(df.site))
    fig, axs = plt.subplots(len(sites), 3, figsize=(7.2, 2.4 * len(sites)), squeeze=False, layout="constrained",
                            gridspec_kw={"width_ratios": [1.3, 1, 1]})
    for r, s in enumerate(sites):
        ax = axs[r, 0]
        y = yrs[yrs.site == s].pivot_table(index="year", columns="source", values="hours", fill_value=0)
        bottom = np.zeros(len(y))
        for src in ("NDROP", "Cloudnet"):
            if src in y:
                ax.bar(y.index, y[src], bottom=bottom, color=COL[src], width=0.75, label=src)
                bottom += y[src].to_numpy()
        ax.set_ylabel(f"{s}\nhours per year")
        ax.legend(loc="lower left", bbox_to_anchor=(0.08, 1.0), ncols=2, borderaxespad=0.2)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        d = df[df.site == s].set_index("run").reindex([x for x in RUNS if x in set(df[df.site == s].run)])
        yy = np.arange(len(d))[::-1]
        for c, (v, lo, hi, xl) in enumerate((("S", "S_lo", "S_hi", "S(100 nm)"),
                                             ("DD", "DD_lo", "DD_hi", "D$_\\Delta$, nm")), start=1):
            ax = axs[r, c]
            ref = d.loc["NDROP alone"] if "NDROP alone" in d.index else None
            if ref is not None and np.isfinite([ref[lo], ref[hi]]).all():
                ax.axvspan(ref[lo], ref[hi], color=COL["NDROP"], alpha=0.12, lw=0)
            for i, (run, row) in enumerate(d.iterrows()):
                col = COL["NDROP"] if run.startswith("NDROP") else COL["Cloudnet"] if run.startswith("Cloudnet") else "0.25"
                ax.plot([row[lo], row[hi]], [yy[i]] * 2, color=col, lw=1.8, alpha=0.7)
                ax.plot(row[v], yy[i], "o", color=col, ms=4.5)
            ax.set_xlabel(xl)
            if not np.isfinite(d[v]).any():
                ax.text(0.5, 0.5, "no zero crossing in range", transform=ax.transAxes, ha="center", color="0.4", fontsize=8)
                ax.set_xticks([])
            ax.set_yticks(yy, [f"{run} ({h} h)" for run, h in zip(d.index, d.hours)] if c == 1 else [])
        for c in range(3):
            axs[r, c].text(-0.02, 1.02, f"{'abc'[c]}{r + 1}", transform=axs[r, c].transAxes, fontweight="bold",
                           fontsize=10, ha="right", va="bottom")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, bbox_inches="tight")


if __name__ == "__main__":
    main()
