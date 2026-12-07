#!/usr/bin/env python
"""ATTO SMPS (60 m inlet, MPI-C) -> hourly NetCDF in the EBAS layout that cloudnet_build.py reads.

    python atto_to_ebas.py                      # F0 v2 files (STP + inlet-loss corrected) -> data/ebas/campina/
    python atto_to_ebas.py --product stp        # the "L2 only STP corrected" files (Oct 2022 - Nov 2024), see below

Input: MPI_data/netcdf_files/ (monthly, ~5-min scans, pnsd = dN/dlogDp in cm-3 at 104 midpoint diameters 10.2-414 nm).
  * f0  : ATTO_SMPS60_F0_v2_f*.nc  (L2, STP and inlet-loss corrected; Feb 2014 - May 2022)
  * stp : ATTO_60_STP_*_v1.nc      (L2, STP corrected only; Oct 2022 - Nov 2024)
Hourly mean of the scans in each hour (>= --min-scans valid scans; a scan is valid when >= half its bins are finite).
Output: data/ebas/campina/ATTO_SMPS60_<product>_hourly.nc with particle_number_size_distribution(time, D), D in nm,
so that  python cloudnet_build.py --der-dir data/cloudnet/campina/der --psd <that file> ...  works unchanged.

Caution (checked 7 Dec 2026): the stp files are 8-40 times higher than f0 in the same season (March median dN/dlogDp at
100 nm: 148 cm-3 in 2022 (f0) and 1993 cm-3 in 2023 (stp); wet-season N(>100 nm) ~1200-1600 cm-3, where f0 years give
70-220). Use them only after MPI-C has confirmed their units and corrections; --scale is there for a confirmed factor.
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
import xarray as xr

PATTERN = {"f0": "ATTO_SMPS60_F0_v2_f*.nc", "stp": "ATTO_60_STP_*_v1.nc"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--product", choices=sorted(PATTERN), default="f0")
    ap.add_argument("--src", default="MPI_data/netcdf_files")
    ap.add_argument("--out-dir", default="data/ebas/campina")
    ap.add_argument("--start", default=None, help="first month to keep, e.g. 2021-06")
    ap.add_argument("--min-scans", type=int, default=6)
    ap.add_argument("--scale", type=float, default=1.0, help="multiply dN/dlogDp by this (only a factor confirmed by MPI-C)")
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.src, PATTERN[a.product])))
    if not files:
        raise SystemExit(f"no {PATTERN[a.product]} in {a.src}")
    parts, diam = [], None
    for f in files:
        with xr.open_dataset(f) as ds:
            t = pd.DatetimeIndex(ds.time.values)
            if a.start and t.max() < pd.Timestamp(a.start):
                continue
            x = ds.pnsd.values.astype(float)
            d = ds.diameters.values.astype(float)
        if diam is None:
            diam = d
        elif not np.allclose(d, diam):
            raise SystemExit(f"{f}: different diameter grid")
        x[x < 0] = np.nan
        ok = np.isfinite(x).mean(axis=1) >= 0.5
        df = pd.DataFrame(x[ok], index=t[ok])
        g = df.groupby(df.index.floor("h"))
        h = g.mean()[g.size() >= a.min_scans]
        parts.append(h)
    h = pd.concat(parts).sort_index()
    h = h[~h.index.duplicated()] * a.scale
    os.makedirs(a.out_dir, exist_ok=True)
    out = os.path.join(a.out_dir, f"ATTO_SMPS60_{a.product}_hourly.nc")
    ds = xr.Dataset({"particle_number_size_distribution": (("time", "D"), h.to_numpy(),
                     {"units": "cm-3", "long_name": "dN/dlogDp, hourly mean of SMPS scans",
                      "comment": f"ATTO 60 m inlet, MPI-C; product {a.product}; scale {a.scale:g}"})},
                    coords={"time": h.index.values, "D": ("D", diam, {"units": "nm", "long_name": "midpoint diameter"})},
                    attrs={"source": "ATTO SMPS (MPI-C, USP); data received Dec 2026",
                           "product": a.product, "scale_applied": a.scale,
                           "files": ";".join(os.path.basename(f) for f in files)})
    ds.to_netcdf(out)
    dl = np.gradient(np.log10(diam))
    n100 = np.nansum(h.to_numpy()[:, diam >= 100] * dl[diam >= 100], axis=1)
    m = pd.Series(n100, index=h.index).resample("MS").median()
    print(f"{out}: {len(h)} hours, {h.index.min():%Y-%m-%d} to {h.index.max():%Y-%m-%d}, {diam.min():.1f}-{diam.max():.1f} nm")
    print("monthly median N(>100 nm), cm-3:")
    print(m.dropna().round(0).to_string())


if __name__ == "__main__":
    main()
