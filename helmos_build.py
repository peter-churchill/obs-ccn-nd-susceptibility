#!/usr/bin/env python
"""Mt Helmos (HAC)2, CALISHTO Oct-Nov 2021: hourly PVM-100 droplet number + station SMPS -> standard Nd-CCN file.

    python helmos_build.py                      # build + quicklook
    python helmos_build.py --min-nd 20          # ignore hours with PVM Nd below 20 cm-3
    python helmos_build.py --precloud-hours 3   # aerosol from the last cloud-free hour within 3 h before (recommended:
                                                # in cloud the station SMPS samples interstitial air, S ~ 0)

Inputs (fetch_insitu_extras.py, Foskinis et al. 2024 dataset, EnviDat doi:10.16904/envidat.537, CC BY-SA):
  figure_2.xlsx          hourly Nd_cm3_PVM100 (+ error), Re_um, Ntot_HAC_amb (SMPS total), PBLH_logical_part_a
  figure_5_boxplot.xlsx  hourly SMPS at HAC2, 43 bins 10-800 nm ("Particle Number Concentration with size equal to")
  data_description.docx  printed here (inlet: total or interstitial?)
The SMPS columns are either dN/dlogDp or per-bin counts; this is decided from the data by comparing both integrals with
Ntot_HAC_amb, and printed. The station is in cloud when the PVM sees droplets, so cloud_frac = 1 on PVM hours. Whether
the SMPS samples whole air in cloud (needed: aerosol before activation) is the open point; the printout of the data
description and the Nd / N_total share are the checks.
Writes results/helmos/helmos_insitu.nc and its quicklook (_quicklook.txt/.csv/.png).
"""
import argparse
import os
import re
import subprocess
import sys
import zipfile

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import arm_ena_nd_pnsd as ae  # noqa: E402

D = "data/insitu/helmos_calishto/"


def docx_text(path):
    with zipfile.ZipFile(path) as z:
        x = z.read("word/document.xml").decode("utf-8", "replace")
    paras = [re.sub(r"<[^>]+>", "", p) for p in re.split(r"</w:p>", x)]
    return [p.strip() for p in paras if p.strip()]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--min-nd", type=float, default=10.0, help="PVM Nd below this (cm-3) is treated as no cloud")
    ap.add_argument("--precloud-hours", type=float, default=0,
                    help="use the SMPS of the last cloud-free hour within this many hours before each in-cloud hour "
                         "(the station SMPS samples interstitial air in cloud); 0 = same-hour SMPS")
    ap.add_argument("--max-rh", type=float, default=95.0, help="cloud-free hour: no PVM Nd and RH below this (%%)")
    ap.add_argument("--out", default=None, help="default results/helmos/helmos_insitu[_precloudNh].nc")
    a = ap.parse_args()
    if a.out is None:
        a.out = "results/helmos/helmos_insitu" + (f"_precloud{a.precloud_hours:g}h" if a.precloud_hours > 0 else "") + ".nc"

    if os.path.exists(D + "data_description.docx"):
        print("== data_description.docx")
        for p in docx_text(D + "data_description.docx"):
            print("  ", p[:300])

    f2 = pd.read_excel(D + "figure_2.xlsx", sheet_name="Data")
    f5 = pd.read_excel(D + "figure_5_boxplot.xlsx", sheet_name="Data")
    for f in (f2, f5):
        f.index = pd.to_datetime(f.pop("DateAndTime")).dt.floor("h")
    f2 = f2[~f2.index.duplicated()]
    f5 = f5[~f5.index.duplicated()]
    cols = [c for c in f5.columns if re.fullmatch(r"D\d+_\d+nm_HAC", c)]
    dp = np.array([float(re.match(r"D(\d+)_(\d+)nm", c).group(1) + "." + re.match(r"D(\d+)_(\d+)nm", c).group(2)) for c in cols])
    o = np.argsort(dp)
    dp, cols = dp[o], [cols[i] for i in o]
    psd = f5[cols].to_numpy(float)
    dlog = np.gradient(np.log10(dp))

    # dN/dlogDp or per-bin counts? compare both integrals with the SMPS total in figure 2
    ntot = f2["Ntot_HAC_amb"].reindex(f5.index).to_numpy(float)
    ok = np.isfinite(ntot) & (ntot > 0) & np.isfinite(psd).all(axis=1)
    r_counts = np.nanmedian(np.nansum(psd[ok], axis=1) / ntot[ok])
    r_dndlog = np.nanmedian(np.nansum(psd[ok] * dlog, axis=1) / ntot[ok])
    as_counts = abs(np.log(r_counts)) < abs(np.log(r_dndlog))
    print(f"\nSMPS bins {dp[0]:.0f}-{dp[-1]:.0f} nm ({len(dp)}); integral / Ntot_HAC_amb: as per-bin counts {r_counts:.2f}, "
          f"as dN/dlogDp {r_dndlog:.2f} ({ok.sum()} hours) -> treating as {'per-bin counts' if as_counts else 'dN/dlogDp'}")
    dndlog = psd / dlog if as_counts else psd

    nd = f2["Nd_cm3_PVM100"].to_numpy(float)
    keep_nd = np.isfinite(nd) & (nd >= a.min_nd)
    t_nd = f2.index[keep_nd]
    psd_ok = f5.index[np.isfinite(dndlog).all(axis=1)]
    P = pd.DataFrame(dndlog, index=f5.index)
    if a.precloud_hours > 0:
        nd_all = f2["Nd_cm3_PVM100"].reindex(f5.index)
        rh_all = f2["RH_Avg"].reindex(f5.index)
        clear = psd_ok[~(nd_all.loc[psd_ok] >= a.min_nd).to_numpy() & (rh_all.loc[psd_ok] < a.max_rh).to_numpy()]
        src, hrs = [], []
        for t in t_nd:
            c = clear[(clear < t) & (clear >= t - pd.Timedelta(hours=a.precloud_hours))]
            if len(c):
                hrs.append(t); src.append(c.max())
        hours, src = pd.DatetimeIndex(hrs), pd.DatetimeIndex(src)
        lag = (hours - src) / pd.Timedelta(hours=1)
        print(f"cloud-free SMPS hours (no PVM Nd, RH < {a.max_rh:g}%): {len(clear)}; in-cloud hours with one within "
              f"{a.precloud_hours:g} h before: {len(hours)} of {len(t_nd)} (median lag {np.median(lag) if len(lag) else np.nan:.0f} h)")
        if len(hours) < 10:
            sys.exit("Too few paired hours.")
        X = P.loc[src].to_numpy()
    else:
        hours = t_nd.intersection(psd_ok)
        lag = np.zeros(len(hours))
        if len(hours) < 10:
            sys.exit("Too few paired hours.")
        X = P.loc[hours].to_numpy()
    print(f"PVM Nd >= {a.min_nd:g}: {keep_nd.sum()} hours; paired: {len(hours)} hours on {hours.normalize().nunique()} days "
          f"({hours.min()} to {hours.max()})")
    cut = 2.0 * ae.RADII_NM
    ccn = np.full((len(hours), len(cut)), np.nan)
    inr = (cut >= dp[0]) & (cut <= dp[-1])
    ccn[:, inr] = ae.cumulative_above(X, dp, cut[inr])
    n_tot = ae.cumulative_above(X, dp, np.array([dp[0]]))[:, 0]
    y = f2["Nd_cm3_PVM100"].loc[hours].to_numpy(float)
    i100 = int(np.argmin(np.abs(cut - 100)))
    print(f"median Nd {np.median(y):.0f}, N(>100) {np.nanmedian(ccn[:, i100]):.0f}, N_total {np.median(n_tot):.0f} cm-3; "
          f"Nd/N(>100) {np.nanmedian(y / ccn[:, i100]):.2f}; Nd > N_total in {np.mean(y > n_tot):.0%} of hours")

    ds = xr.Dataset(
        {"CDNC": ("time", y, {"units": "cm-3", "long_name": "hourly PVM-100 cloud droplet number (HAC2, in cloud)"}),
         "CDNC_err": ("time", f2["error_Nd_cm3_PVM100"].loc[hours].to_numpy(float), {"units": "cm-3"}),
         "CCN": (("time", "radius"), ccn, {"units": "cm-3", "long_name": "N(D > 2*radius) from the HAC2 SMPS" + (" (last cloud-free hour before)" if a.precloud_hours > 0 else "")}),
         "N_tot": ("time", n_tot, {"units": "cm-3"}),
         "psd_lag_h": ("time", np.asarray(lag, float), {"units": "h", "long_name": "age of the SMPS hour used (0 = same hour)"}),
         "cloud_frac": ("time", np.ones(len(hours)), {"units": "1", "long_name": "1: station in cloud (PVM Nd present)"}),
         "Re_um": ("time", f2["Re_um"].loc[hours].to_numpy(float), {"units": "um"}),
         "ftl_pbl_flag": ("time", f2["PBLH_logical_part_a"].loc[hours].to_numpy(float),
                          {"long_name": "PBLH_logical_part_a: 0/1 FTL/PBL (see Foskinis et al. 2024)"})},
        coords={"time": hours.values, "radius": ("radius", ae.RADII_NM, {"units": "nm"}),
                "diameter": ("radius", cut, {"units": "nm"})},
        attrs={"site": "Mt Helmos (HAC)2, Greece, 2314 m (CALISHTO 2021; PVM-100 Nd + SMPS)",
               "source": "Foskinis et al. 2024 ACP 24 9827; EnviDat doi:10.16904/envidat.537 (CC BY-SA)",
               "smps_columns_read_as": "per-bin counts" if as_counts else "dN/dlogDp"})
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    ds.to_netcdf(a.out)
    ql = a.out[:-3] + "_quicklook.txt"
    with open(ql, "w") as fh:
        subprocess.run([sys.executable, "-u", "arm_ena_nd_pnsd.py", "quicklook", a.out, "--min-cloud-frac", "0.5"],
                       stdout=fh, stderr=subprocess.STDOUT, check=False)
    print(f"Wrote {a.out}")
    for line in open(ql, encoding="utf-8", errors="replace"):
        if line.startswith(("Using", "S(100", "D_Delta")):
            print("  ", line.rstrip())


if __name__ == "__main__":
    main()
