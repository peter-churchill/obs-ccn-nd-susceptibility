#!/usr/bin/env python
"""Cross-check the Cloudnet coupling measure (model LCL, Cloudnet cloud base) against ARM at a site with both.

    python coupling_check.py --site sgp
    python coupling_check.py --site sgp --met-dir <dir of sgpmetE13 files>     # ARM LCL for every Cloudnet hour
    python coupling_check.py --site ena

Splits dz = cloud base - surface LCL into its two halves and swaps each between the two sources:
  LCL         model (Cloudnet model file, 2-m T and Td)   vs  ARM surface met (lcl_height in the NDROP build)
  cloud base  Cloudnet (lowest retrieved liquid pixel)    vs  ARSCL (cloud_base_height in the NDROP build)
on the hours both builds share (cloud_frac >= --min-cf in both), and reports % coupled (dz <= 150 m) for all four
combinations. If model LCL + ARSCL base gives the NDROP number, the cloud base is the culprit; if ARM LCL + Cloudnet
base gives it, the model LCL is.
With --met-dir the ARM LCL is also computed for every Cloudnet hour (not only the NDROP daytime-overcast ones), so the
model-LCL bias can be checked by season and hour of day, and % coupled redone for the full Cloudnet set.

Writes results/cloud_heights/coupling_check_<site>.csv and figures/cloud_heights/coupling_check_<site>.png.
Needs the *_lcl_v2.csv table from `python cloudnet_lcl.py --stage plot` (it is computed here if missing).
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cloudnet_lcl import COUPLED_DZ, lcl_for_build, sources  # noqa: E402

DEFAULT = {"sgp": ("SGP (Cloudnet)", "SGP"), "ena": ("ENA (Cloudnet, SMPS)", "ENA (UHSAS)")}
MET_T = ["temp_mean", "temp", "air_temperature", "temperature"]
MET_RH = ["rh_mean", "rh", "relative_humidity", "rel_humidity"]


def arm_met_lcl(met_dir):
    """Hourly surface LCL (m) from ARM met files (strict QC: qc_<var> == 0), as arm_ena_nd_pnsd.read_met_lcl."""
    files = sorted(glob.glob(os.path.join(met_dir, "*.nc")) + glob.glob(os.path.join(met_dir, "*.cdf")))
    if not files:
        sys.exit(f"No met files in {met_dir}")
    parts = []
    for f in files:
        with xr.open_dataset(f) as ds:
            tn = next((n for n in MET_T if n in ds and ds[n].dims == ("time",)), None)
            rn = next((n for n in MET_RH if n in ds and ds[n].dims == ("time",)), None)
            if tn is None or rn is None:
                continue
            t, rh = ds[tn], ds[rn]
            if f"qc_{tn}" in ds:
                t = t.where(ds[f"qc_{tn}"] == 0)
            if f"qc_{rn}" in ds:
                rh = rh.where(ds[f"qc_{rn}"] == 0)
            t, rh = t.values.astype(float), rh.values.astype(float)
            if str(ds[tn].attrs.get("units", "")).strip() in ("K", "kelvin"):
                t = t - 273.15
            if np.nanmax(rh) <= 1.5:
                rh = rh * 100.0
            parts.append(pd.DataFrame({"t": t, "rh": rh}, index=pd.DatetimeIndex(ds["time"].values)))
    if not parts:
        sys.exit(f"No temperature/RH variables found in {met_dir}")
    df = pd.concat(parts).sort_index()
    df = df[~df.index.duplicated()]
    df = df[(df.rh > 1) & (df.rh <= 105) & (df.t > -60) & (df.t < 50)]
    a, b = 17.625, 243.04
    g = np.log(df.rh.clip(upper=100) / 100.0) + a * df.t / (b + df.t)
    return (125.0 * (df.t - b * g / (a - g))).resample("1h").mean()


def hourly(nc, names):
    with xr.open_dataset(nc) as ds:
        t = pd.DatetimeIndex(ds.time.values).floor("h")
        d = pd.DataFrame({k: (ds[v].values.astype(float) if v in ds else np.nan) for k, v in names.items()}, index=t)
    return d[~d.index.duplicated()]


def stats(x, y):
    """Median and IQR of x - y, correlation, n."""
    ok = np.isfinite(x) & np.isfinite(y)
    d = (x - y)[ok]
    if ok.sum() < 3:
        return dict(n=int(ok.sum()), med=np.nan, q25=np.nan, q75=np.nan, r=np.nan)
    return dict(n=int(ok.sum()), med=float(np.median(d)), q25=float(np.percentile(d, 25)),
                q75=float(np.percentile(d, 75)), r=float(np.corrcoef(x[ok], y[ok])[0, 1]))


def pct_coupled(dz):
    dz = dz[np.isfinite(dz)]
    return (100 * np.mean(dz <= COUPLED_DZ), len(dz)) if len(dz) else (np.nan, 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--site", default="sgp", help="sgp or ena (sets the two labels below)")
    ap.add_argument("--cloudnet-label", help="label of the Cloudnet build in plot_s_at_ddelta.SOURCES")
    ap.add_argument("--ndrop-label", help="label of the NDROP build in plot_s_at_ddelta.SOURCES")
    ap.add_argument("--met-dir", help="ARM surface met files (e.g. sgpmetE13.b1) for the ARM LCL at every Cloudnet hour")
    ap.add_argument("--min-cf", type=float, default=0.5)
    a = ap.parse_args()
    cl_lab, nd_lab = DEFAULT.get(a.site, (None, None))
    cl_lab, nd_lab = a.cloudnet_label or cl_lab, a.ndrop_label or nd_lab
    srcs = {s["label"]: s for s in sources([])}
    if cl_lab not in srcs or nd_lab not in srcs:
        sys.exit(f"Need both builds; labels found: {sorted(srcs)}")
    cl_src, nd_src = srcs[cl_lab], srcs[nd_lab]
    print(f"Cloudnet: {cl_src['nc']}\nNDROP:    {nd_src['nc']}")

    c = lcl_for_build(cl_src)                                       # model LCL, Cloudnet base
    c = c[~c.index.duplicated()]
    c["cf"] = hourly(cl_src["nc"], {"cf": "cloud_frac"})["cf"].reindex(c.index).to_numpy()
    n = hourly(nd_src["nc"], {"cf": "cloud_frac", "lcl": "lcl_height", "base": "cloud_base_height"})
    if not np.isfinite(n["lcl"]).any():
        sys.exit(f"{nd_src['nc']} has no lcl_height (built without --met-dir)")
    c = c[c["cf"] >= a.min_cf]
    n = n[n["cf"] >= a.min_cf]
    j = pd.DataFrame({"lcl_model": c["lcl_height"], "base_cloudnet": c["cloud_base_height"]}).join(
        pd.DataFrame({"lcl_arm": n["lcl"], "base_arscl": n["base"]}), how="inner")
    print(f"\nShared hours (cloud_frac >= {a.min_cf} in both): {len(j)}  "
          f"({j.index.min():%Y-%m} to {j.index.max():%Y-%m})" if len(j) else "\nNo shared hours.")
    if len(j) < 20:
        sys.exit("Too few shared hours for a comparison.")

    sl = stats(j.lcl_model.values, j.lcl_arm.values)
    sb = stats(j.base_cloudnet.values, j.base_arscl.values)
    print(f"LCL   model - ARM met:     median {sl['med']:+6.0f} m [{sl['q25']:+.0f}, {sl['q75']:+.0f}]  r {sl['r']:.2f}  n {sl['n']}")
    print(f"Base  Cloudnet - ARSCL:    median {sb['med']:+6.0f} m [{sb['q25']:+.0f}, {sb['q75']:+.0f}]  r {sb['r']:.2f}  n {sb['n']}")
    combos = {"Cloudnet base - model LCL (as in the figure)": j.base_cloudnet - j.lcl_model,
              "Cloudnet base - ARM LCL": j.base_cloudnet - j.lcl_arm,
              "ARSCL base - model LCL": j.base_arscl - j.lcl_model,
              "ARSCL base - ARM LCL (as NDROP)": j.base_arscl - j.lcl_arm}
    keep = np.isfinite(np.column_stack([v.values for v in combos.values()])).all(axis=1)
    print(f"\n% coupled (dz <= {COUPLED_DZ:.0f} m) on the {keep.sum()} shared hours with all four:")
    for k, v in combos.items():
        p, _ = pct_coupled(v.values[keep])
        print(f"  {k:46s} {p:5.1f}%   dz median {np.median(v.values[keep]):6.0f} m")

    seas = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM", 6: "JJA", 7: "JJA", 8: "JJA",
            9: "SON", 10: "SON", 11: "SON"}
    full = None
    if a.met_dir:
        arm = arm_met_lcl(a.met_dir)
        full = pd.DataFrame({"lcl_model": c["lcl_height"], "base_cloudnet": c["cloud_base_height"]})
        full["lcl_arm"] = arm.reindex(full.index).to_numpy()
        s = stats(full.lcl_model.values, full.lcl_arm.values)
        print(f"\nAll Cloudnet hours with ARM met ({s['n']} of {len(full)}):")
        print(f"  LCL model - ARM:  median {s['med']:+6.0f} m [{s['q25']:+.0f}, {s['q75']:+.0f}]  r {s['r']:.2f}")
        for lab, dz in (("model LCL", full.base_cloudnet - full.lcl_model), ("ARM LCL", full.base_cloudnet - full.lcl_arm)):
            ok = np.isfinite(full.lcl_arm.values)
            p, k = pct_coupled(dz.values[ok])
            print(f"  Cloudnet base - {lab:9s}: {p:5.1f}% coupled ({k} h)")
        src_bias = full
    else:
        src_bias = j
        print("\n(No --met-dir: ARM LCL only on the NDROP hours. For every Cloudnet hour pass the sgpmetE13 folder;"
              "\n find it with:  find data -maxdepth 4 -type d -iname '*met*'  )")
    d = src_bias.lcl_model - src_bias.lcl_arm
    by = pd.DataFrame({"d": d, "s": [seas[m] for m in src_bias.index.month], "h": src_bias.index.hour}).dropna()
    print("\nModel - ARM LCL by season (median, n):  " + "  ".join(
        f"{k} {g.d.median():+.0f} ({len(g)})" for k, g in by.groupby("s")))
    print("Model - ARM LCL by UTC hour block:      " + "  ".join(
        f"{h0:02d}-{h0 + 5:02d} {g.d.median():+.0f} ({len(g)})" for h0, g in by.groupby(by.h // 6 * 6)))

    os.makedirs("results/cloud_heights", exist_ok=True)
    out = f"results/cloud_heights/coupling_check_{a.site}.csv"
    (full.join(j[["base_arscl"]], how="left") if full is not None else j).to_csv(out, float_format="%.1f")
    plot(j, combos, keep, a.site.upper(), sl, sb, f"figures/cloud_heights/coupling_check_{a.site}.png")
    print(f"\nSaved {out} and figures/cloud_heights/coupling_check_{a.site}.png")


def plot(j, combos, keep, site, sl, sb, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "legend.fontsize": 7, "legend.frameon": False, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.dpi": 300})
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6), layout="constrained")
    for ax, (x, y, s, lab) in zip(axs[:2], ((j.lcl_arm, j.lcl_model, sl, "LCL"),
                                            (j.base_arscl, j.base_cloudnet, sb, "cloud base"))):
        ax.scatter(x, y, s=3, alpha=0.35, color="C0", lw=0)
        hi = np.nanpercentile(np.r_[x, y], 99)
        ax.plot([0, hi], [0, hi], "k-", lw=0.8)
        ax.set_xlim(0, hi)
        ax.set_ylim(0, hi)
        ax.set_aspect("equal")
        ax.text(0.03, 0.97, f"median diff {s['med']:+.0f} m\nr = {s['r']:.2f}, n = {s['n']}",
                transform=ax.transAxes, va="top", fontsize=7)
    axs[0].set_xlabel("ARM met LCL, m")
    axs[0].set_ylabel("Cloudnet model LCL, m")
    axs[1].set_xlabel("ARSCL cloud base, m")
    axs[1].set_ylabel("Cloudnet cloud base, m")
    bins = np.arange(-1000, 3050, 100)
    styles = [("C3", "--"), ("C1", "-."), ("C2", ":"), ("k", "-")]
    for (k, v), (col, ls) in zip(combos.items(), styles):
        x = v.values[keep]
        p, _ = pct_coupled(x)
        ax = axs[2]
        ax.hist(x[(x >= -1000) & (x <= 3000)], bins=bins, histtype="step", color=col, ls=ls, lw=1.2,
                weights=np.full(int(((x >= -1000) & (x <= 3000)).sum()), 1.0 / (len(x) * 100)),
                label=f"{k.split(' (')[0]}: {p:.0f}%")
    axs[2].axvline(COUPLED_DZ, color="0.5", ls=":", lw=0.8)
    axs[2].set_xlabel("cloud base − LCL, m")
    axs[2].set_ylabel("density, m$^{-1}$")
    axs[2].legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), ncols=1, title="% coupled", title_fontsize=7)
    for ax, l in zip(axs, "abc"):
        ax.set_title(l, loc="left", fontweight="bold", fontsize=9)
    fig.suptitle(f"{site}: Cloudnet coupling inputs vs ARM, {int(keep.sum())} shared hours", fontsize=9)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, bbox_inches="tight")


if __name__ == "__main__":
    main()
