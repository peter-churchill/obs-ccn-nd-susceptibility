#!/usr/bin/env python
"""ACE-ENA in-cloud pairing: does a residual COUNT do as well as the residual SIZE distribution?

At CHAPS, TCAP and CACTI only a CPC sat behind the CVI, while the sizers stayed on the isokinetic inlet. There the
in-cloud total can only be built as

    N_total(>D) = N_interstitial(>D) + N_res            (count-only: every residual counted above every D)

which is exact for D below the smallest residual and too high where the residual sizes overlap D. ACE-ENA has the
sized residuals (raw FIMS behind the CVI), so the two can be compared on the same passes:

    sized        CCN_res(D) + CCN_int(D)                      the Virtanen-style total (aircraft_cvi.py)
    count_fims   CCN_int(D) + N_res        N_res = FIMS residual number (isolates the effect of sizing alone)
    count_cpc    CCN_int(D) + N_res_cpc    CVI-side CPC / EF (what a CPC-only campaign has)
    count_probe  CCN_int(D) + Nd_above_cut cloud-probe droplets above the CVI cut (no CVI count at all)

Each version is written as a copy of the input with CCN replaced (same passes for all), arm_ena_nd_pnsd.py quicklook
is run on it (same day-block bootstrap), and the S(D) / r(D) / delta(D) profiles are drawn together.
The script also prints where the residuals lie in size: the share of residual number below D.

    python ace_ena_count_vs_sized.py [--file results/aircraft/ace-ena_aircraft_cvi.nc]
"""
import argparse
import re
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xarray as xr  # noqa: E402

HERE = Path(__file__).resolve().parent
p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
p.add_argument("--file", default="results/aircraft/ace-ena_aircraft_cvi.nc",
               help="aircraft_build.py --aerosol-pairing cvi output (needs CCN_res, CCN_int, N_res)")
p.add_argument("--outdir", default="results/aircraft/count_vs_sized")
p.add_argument("--fig", default="figures/aircraft/ace-ena_count_vs_sized.png")
p.add_argument("--min-share", type=float, default=0.7,
               help="keep a count variant on the common passes only if they retain this share of the sized passes")
a = p.parse_args()

ds = xr.open_dataset(a.file)
need = ["CCN_res", "CCN_int", "N_res", "CDNC", "diameter"]
miss = [v for v in need if v not in ds]
if miss:
    sys.exit(f"{a.file} lacks {miss}; build it with aircraft_build.py --aerosol-pairing cvi --cvi-component total")
D = ds["diameter"].values
cres, cint = ds["CCN_res"].values, ds["CCN_int"].values
sized = cres + cint
counts = {"count_fims": ds["N_res"].values}
for k, v in (("count_cpc", "N_res_cpc"), ("count_probe", "Nd_above_cut")):
    if v in ds and np.isfinite(ds[v].values).any():
        counts[k] = ds[v].values
n_all = len(ds.time)
ok_sized = np.isfinite(sized).any(axis=1) & np.isfinite(ds["CDNC"].values)

# common passes: sized and every count variant finite; drop a variant that would cost too many passes
keep = ok_sized & np.isfinite(counts["count_fims"])
for k in [k for k in counts if k != "count_fims"]:
    m = keep & np.isfinite(counts[k]) & (counts[k] > 0)
    if m.sum() >= a.min_share * keep.sum():
        keep = m
    else:
        print(f"{k}: finite on only {(keep & np.isfinite(counts[k])).sum()} of {keep.sum()} passes; left out")
        counts.pop(k)
print(f"{a.file}: {n_all} passes; {keep.sum()} common to all versions ({', '.join(['sized'] + list(counts))})")

# where do the residuals lie in size? share of residual number (FIMS range) below D, per pass
nres = counts["count_fims"]
with np.errstate(invalid="ignore", divide="ignore"):
    below = 1.0 - cres / nres[:, None]
print("\nShare of residual number below D (median and IQR over passes) - where count-only overstates N(>D):")
for d in (50, 70, 90, 100, 120, 150, 200):
    j = int(np.argmin(np.abs(D - d)))
    x = below[keep, j]
    x = x[np.isfinite(x)]
    print(f"  D = {D[j]:5.0f} nm   {np.median(x):5.2f}  ({np.quantile(x, .25):.2f}-{np.quantile(x, .75):.2f})")

out = Path(a.outdir)
out.mkdir(parents=True, exist_ok=True)
variants = {"sized": sized, **{k: cint + v[:, None] for k, v in counts.items()}}
res = {}
pat_s = re.compile(r"S\(100 nm\) = ([-\d.]+)\s+95% CI \[([-\d.]+), ([-\d.]+)\]")
pat_d = re.compile(r"D_Delta = ([\d.]+) nm\s+95% CI \[([\d.]+), ([\d.]+)\]")
for name, ccn in variants.items():
    f = out / f"ace-ena_cvi_{name}.nc"
    d = ds.isel(time=np.where(keep)[0]).copy()
    d["CCN"] = (("time", "radius"), ccn[keep], {"units": "cm-3", "long_name": f"N(D > 2*radius), in-cloud total, {name}"})
    d.attrs["note"] = str(ds.attrs.get("note", "")) + f" | ace_ena_count_vs_sized.py variant {name}"
    if f.exists():
        f.unlink()
    d.to_netcdf(f)
    r = subprocess.run([sys.executable, str(HERE / "arm_ena_nd_pnsd.py"), "quicklook", str(f), "--min-cloud-frac", "0.5"],
                       capture_output=True, text=True)
    txt = r.stdout + r.stderr
    if r.returncode != 0:
        print(f"\n{name}: quicklook failed\n{txt[-1500:]}")
        continue
    s, dd = pat_s.search(txt), pat_d.search(txt)
    tab = pd.read_csv(f.with_name(f.stem + "_quicklook.csv"))
    res[name] = dict(tab=tab, S=s.groups() if s else None, D=dd.groups() if dd else None)

print(f"\n{'version':12s}  S(100 nm) [95% CI]        D_Delta [95% CI] (nm)")
for k, v in res.items():
    s = f"{float(v['S'][0]):5.2f} [{float(v['S'][1]):5.2f}, {float(v['S'][2]):5.2f}]" if v["S"] else "  n/a"
    dd = f"{float(v['D'][0]):4.0f} [{float(v['D'][1]):4.0f}, {float(v['D'][2]):4.0f}]" if v["D"] else "no crossing"
    print(f"{k:12s}  {s:26s} {dd}")
if "sized" in res:
    t0 = res["sized"]["tab"].set_index("D_nm")
    print("\nS(D) of each count version minus the sized version:")
    print("  D (nm)   " + "  ".join(f"{k:>12s}" for k in res if k != "sized"))
    for d in (50, 70, 90, 110, 130, 150, 190, 250):
        j = t0.index[np.argmin(np.abs(t0.index - d))]
        row = [res[k]["tab"].set_index("D_nm").loc[j, "S"] - t0.loc[j, "S"] for k in res if k != "sized"]
        print(f"  {j:6.0f}   " + "  ".join(f"{x:12.2f}" for x in row))

# figure: S(D) with CI, r(D), delta(D); sized version dark, count versions coloured
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 400, "savefig.bbox": "tight", "legend.frameon": False})
col = {"sized": "#222222", "count_fims": "#0072B2", "count_cpc": "#E69F00", "count_probe": "#009E73"}
lab = {"sized": "sized residuals + interstitial", "count_fims": "residual count (FIMS) + interstitial",
       "count_cpc": "residual count (CVI CPC / EF) + interstitial", "count_probe": "droplets above cut + interstitial"}
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.6), sharex=True, gridspec_kw=dict(wspace=0.35))
for k, v in res.items():
    t = v["tab"]
    lw = 2.0 if k == "sized" else 1.3
    ax[0].fill_between(t.D_nm, t.S_lo, t.S_hi, color=col[k], alpha=0.12 if k == "sized" else 0.08, lw=0)
    ax[0].plot(t.D_nm, t.S, color=col[k], lw=lw, label=lab[k])
    ax[1].plot(t.D_nm, t.r, color=col[k], lw=lw)
    ax[2].plot(t.D_nm, t.delta_dex, color=col[k], lw=lw)
for x, yl in zip(ax, ("susceptibility S", "correlation r", "log10 Nd - log10 N(>D)")):
    x.set_xlabel("cutoff diameter D (nm)")
    x.set_ylabel(yl)
ax[2].axhline(0, color="0.6", lw=0.8, ls=(0, (3, 3)))
fig.suptitle(f"ACE-ENA in cloud, same {keep.sum()} passes: residual sizes vs residual count", x=0.08, ha="left", y=1.08, fontsize=9)
for x, letter in zip(ax, "abc"):
    x.text(-0.22, 1.04, letter, transform=x.transAxes, fontweight="bold", fontsize=10)
fig.legend(loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.2))
Path(a.fig).parent.mkdir(parents=True, exist_ok=True)
fig.savefig(a.fig)
print(f"\nSaved {a.fig}; per-version files and quicklook tables in {out}/")
