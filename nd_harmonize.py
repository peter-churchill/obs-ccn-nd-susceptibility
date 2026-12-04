#!/usr/bin/env python
"""Cloudnet and ARM NDROP droplet number on the same hours with the same aerosol: how far apart are they, and what
does the difference do to S(100 nm) and D_Delta?

    python -u nd_harmonize.py                       # every pair in PAIRS whose two files exist
    python -u nd_harmonize.py --pairs SGP ENA       # some of them
    python -u nd_harmonize.py --aerosol cloudnet    # aerosol from the Cloudnet build instead of the NDROP build

For each site with both a Cloudnet build and an NDROP build (same layout: CDNC, CCN(diameter), cloud_frac):
  1. each file keeps the hours that pass its own synthesis screens
       NDROP:    cloud_frac >= --cf-ndrop (0.8), Nd error / Nd <= --max-rel-err (0.5)
       Cloudnet: cloud_frac >= --cf-cloudnet (0.5), cloud base <= 2000 m, cloud top <= 3000 m
     and only the hours kept by both are used (NDROP is daytime only, so Cloudnet is cut to daytime too);
  2. both get the same aerosol, N(>D) from the NDROP build (ARM SMPS or UHSAS) unless --aerosol cloudnet;
  3. the standard quicklook (day-block bootstrap) runs three times on those hours: Nd from NDROP, Nd from
     Cloudnet, and Cloudnet divided by the median Cloudnet/NDROP ratio.
A constant factor between the two retrievals leaves S unchanged and moves D_Delta, so the third run shows how much
of the D_Delta difference a single calibration factor removes.
Writes results/nd_harmonize.csv (one row per site and Nd source), results/nd_harmonize_hours.csv (matched hours) and
figures/synthesis/nd_harmonize.png (Cloudnet vs NDROP per site, and the ratio per month).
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
import matplotlib.ticker

# name, NDROP build, Cloudnet build. Add rows as builds appear (NSA, Oliktok, Bankhead, Andoya, ... if NDROP exists).
PAIRS = [
    ("SGP", "results/sgp/sgp_2016_2025_smps.nc", "results/sgp/sgp_cloudnet.nc"),
    ("ENA (SMPS)", "results/ena/ena_2022_2026_smps.nc", "results/ena/ena_cloudnet_gen_smps.nc"),    # der generated from categorize
    ("ENA (UHSAS)", "results/ena/ena_2014_2023_uhsas.nc", "results/ena/ena_cloudnet_gen_uhsas.nc"),
    ("ENA (SMPS, portal 2026 der)", "results/ena/ena_2022_2026_smps.nc", "results/ena/ena_cloudnet_smps.nc"),
    ("LASIC", "results/lasic/lasic_2016_2017_smps.nc", "results/lasic/lasic_cloudnet_smps.nc"),
]
NUM = r"(-?[\d.]+|nan)"
COL = {"NDROP": "#3B6FB6", "Cloudnet": "#E07B00", "Cloudnet / ratio": "0.45"}


def screened(path, cf_min, rel_err=None, max_base=None, max_top=None):
    ds = xr.open_dataset(path).load()
    ds.close()
    m = (ds.cloud_frac.values >= cf_min) & np.isfinite(ds.CDNC.values) & (ds.CDNC.values > 0)
    if rel_err is not None and "drop_number_conc_toterror" in ds:
        m &= ds.drop_number_conc_toterror.values / ds.CDNC.values <= rel_err
    if max_base is not None and "cloud_base_height" in ds:
        m &= ds.cloud_base_height.values <= max_base
    if max_top is not None and "cloud_top_height" in ds:
        m &= ds.cloud_top_height.values <= max_top
    ds = ds.isel(time=np.nonzero(m)[0])
    t = pd.DatetimeIndex(ds.time.values).round("h")
    keep = ~t.duplicated()
    ds = ds.isel(time=np.nonzero(keep)[0]).assign_coords(time=t[keep])
    return ds


def quicklook(path, n_boot):
    out = subprocess.run([sys.executable, "-u", "arm_ena_nd_pnsd.py", "quicklook", path, "--min-cloud-frac", "0",
                          "--n-boot", str(n_boot)], capture_output=True, text=True, errors="replace").stdout
    r = dict(S=np.nan, S_lo=np.nan, S_hi=np.nan, DD=np.nan, DD_lo=np.nan, DD_hi=np.nan)
    m = re.search(rf"S\(100 nm\) = {NUM}\s+95% CI \[{NUM}, {NUM}\]", out)
    if m:
        r.update(S=float(m[1]), S_lo=float(m[2]), S_hi=float(m[3]))
    m = re.search(rf"D_Delta = {NUM} nm\s+95% CI \[{NUM}, {NUM}\]", out)
    if m:
        r.update(DD=float(m[1]), DD_lo=float(m[2]), DD_hi=float(m[3]))
    if not np.isfinite(r["S"]):
        print("   quicklook gave no S; last lines:\n   " + "\n   ".join(out.strip().splitlines()[-4:]))
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", nargs="+", default=None, help="names from PAIRS (default all that exist)")
    ap.add_argument("--aerosol", choices=["ndrop", "cloudnet"], default="ndrop")
    ap.add_argument("--cf-ndrop", type=float, default=0.8)
    ap.add_argument("--cf-cloudnet", type=float, default=0.5)
    ap.add_argument("--max-rel-err", type=float, default=0.5)
    ap.add_argument("--min-hours", type=int, default=30)
    ap.add_argument("--n-boot", type=int, default=300)
    a = ap.parse_args()
    rows, hours = [], []
    with tempfile.TemporaryDirectory(dir="results") as tmp:
        for name, f_nd, f_cn in PAIRS:
            if a.pairs and not any(name.lower().startswith(p.lower()) for p in a.pairs):
                continue
            missing = [f for f in (f_nd, f_cn) if not os.path.exists(f)]
            if missing:
                print(f"{name}: missing {', '.join(missing)}; skipped")
                continue
            nd = screened(f_nd, a.cf_ndrop, rel_err=a.max_rel_err)
            cn = screened(f_cn, a.cf_cloudnet, max_base=2000, max_top=3000)
            common = nd.time.to_index().intersection(cn.time.to_index())
            print(f"\n{name}: NDROP {nd.time.size} h, Cloudnet {cn.time.size} h after own screens, {len(common)} h in both")
            if len(common) < a.min_hours:
                print(f"  fewer than {a.min_hours} common hours; skipped")
                continue
            nd, cn = nd.sel(time=common), cn.sel(time=common)
            if not np.allclose(nd.diameter.values, cn.diameter.values):
                sys.exit(f"{name}: the two builds have different diameter grids")
            aer = nd if a.aerosol == "ndrop" else cn
            y_nd, y_cn = nd.CDNC.values, cn.CDNC.values
            ccn = aer.CCN.values
            ok = np.isfinite(ccn).any(axis=1)
            ratio = y_cn / y_nd
            k = float(np.nanmedian(ratio[ok]))
            r_log = float(np.corrcoef(np.log(y_nd[ok]), np.log(y_cn[ok]))[0, 1])
            q25, q75 = np.nanpercentile(ratio[ok], [25, 75])
            print(f"  Cloudnet / NDROP: median {k:.2f} [IQR {q25:.2f}-{q75:.2f}], r(log) = {r_log:.2f}, "
                  f"{ok.sum()} h with aerosol ({a.aerosol} build)")
            t = common[ok]
            hours.append(pd.DataFrame({"site": name, "time": t, "Nd_ndrop": y_nd[ok], "Nd_cloudnet": y_cn[ok],
                                       "N100": ccn[ok][:, int(np.argmin(np.abs(aer.diameter.values - 100)))]}))
            for src, y in (("NDROP", y_nd), ("Cloudnet", y_cn), ("Cloudnet / ratio", y_cn / k)):
                ds = xr.Dataset({"CDNC": ("time", y[ok]), "CCN": (("time", "radius"), ccn[ok]),
                                 "cloud_frac": ("time", np.ones(ok.sum()))},
                                coords={"time": t, "diameter": ("radius", aer.diameter.values)})
                path = os.path.join(tmp, "h.nc")
                ds.to_netcdf(path)
                r = quicklook(path, a.n_boot)
                os.remove(path)
                rows.append(dict(site=name, nd_source=src, hours=int(ok.sum()), days=len(set(t.normalize())),
                                 ratio_median=k, ratio_q25=q25, ratio_q75=q75, r_log=r_log, aerosol=a.aerosol, **r))
                print(f"  {src:17s} S(100) {r['S']:.2f} [{r['S_lo']:.2f}, {r['S_hi']:.2f}]   "
                      f"D_Delta {r['DD']:.0f} [{r['DD_lo']:.0f}, {r['DD_hi']:.0f}] nm", flush=True)
    if not rows:
        sys.exit("nothing to compare")
    pd.DataFrame(rows).to_csv("results/nd_harmonize.csv", index=False, float_format="%.4g")
    h = pd.concat(hours)
    h.to_csv("results/nd_harmonize_hours.csv", index=False, float_format="%.4g")
    plot(h, "figures/synthesis/nd_harmonize.png")
    print("\nSaved results/nd_harmonize.csv, results/nd_harmonize_hours.csv and figures/synthesis/nd_harmonize.png")


def plot(h, out):
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "legend.fontsize": 7, "legend.frameon": False, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.dpi": 300})
    sites = list(dict.fromkeys(h.site))
    fig, axs = plt.subplots(len(sites), 2, figsize=(7.2, 2.6 * len(sites)), squeeze=False, layout="constrained",
                            gridspec_kw={"width_ratios": [1, 1.6]})
    for r, s in enumerate(sites):
        d = h[h.site == s]
        ax = axs[r, 0]
        hb = ax.hexbin(np.log10(d.Nd_ndrop), np.log10(d.Nd_cloudnet), gridsize=30, mincnt=1, cmap="Blues", lw=0)
        lo = np.nanpercentile(np.log10(np.r_[d.Nd_ndrop, d.Nd_cloudnet]), 0.5) - 0.1
        hi = np.nanpercentile(np.log10(np.r_[d.Nd_ndrop, d.Nd_cloudnet]), 99.5) + 0.1
        ax.plot([lo, hi], [lo, hi], color="0.5", lw=0.8, ls=":")
        k = np.nanmedian(d.Nd_cloudnet / d.Nd_ndrop)
        ax.plot([lo, hi], [lo + np.log10(k), hi + np.log10(k)], color="#E07B00", lw=1, label="median ratio")
        ax.plot([], [], color="0.5", lw=0.8, ls=":", label="1:1")
        ax.legend(loc="lower right")
        ax.set(xlim=(lo, hi), ylim=(lo, hi), xlabel="log$_{10}$ Nd NDROP, cm$^{-3}$",
               ylabel="log$_{10}$ Nd Cloudnet, cm$^{-3}$")
        ax.text(0.03, 0.97, f"{s}\n{len(d)} h; median ratio {k:.2f}", transform=ax.transAxes, va="top", fontsize=7)
        fig.colorbar(hb, ax=ax, label="hours", shrink=0.8)
        ax = axs[r, 1]
        m = d.assign(ratio=d.Nd_cloudnet / d.Nd_ndrop).set_index("time").ratio
        g = m.groupby(m.index.to_period("M"))
        st = pd.DataFrame({"med": g.median(), "q25": g.quantile(0.25), "q75": g.quantile(0.75), "n": g.size()})
        st = st[st.n >= 10]
        if st.empty:
            ax.text(0.5, 0.5, "no month with >= 10 h", transform=ax.transAxes, ha="center", color="0.4", fontsize=8)
            ax.set_xticks([])
        x = st.index.to_timestamp()
        ax.vlines(x, st.q25, st.q75, color="#E07B00", alpha=0.5, lw=2)
        ax.plot(x, st.med, "o", color="#E07B00", ms=3.5)
        ax.axhline(1, color="0.5", lw=0.8, ls=":")
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}" if f"{v:g}"[0] in "25" else ""))
        ax.set_ylabel("Cloudnet / NDROP")
        ax.set_title("monthly median and 25-75 % (months with >= 10 h)", loc="left", fontsize=8)
        for c in range(2):
            axs[r, c].text(-0.02, 1.02, f"{'ab'[c]}{r + 1}", transform=axs[r, c].transAxes, fontweight="bold",
                           fontsize=10, ha="right", va="bottom")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, bbox_inches="tight")


if __name__ == "__main__":
    main()
