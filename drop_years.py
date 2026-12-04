#!/usr/bin/env python
"""Drop whole years from a built Nd-CCN file and rerun the standard quicklook.

    python drop_years.py results/norunda/norunda_cloudnet.nc --drop 2024 --out results/norunda/norunda_cloudnet_no2024.nc
    python drop_years.py results/hyytiala/hyytiala_cloudnet.nc --drop 2022 --out results/hyytiala/hyytiala_cloudnet_no2022.nc
    python drop_years.py results/norunda/norunda_cloudnet.nc --drop-range 2024-01-01 2025-06-30 \
        --out results/norunda/norunda_cloudnet_nofault.nc --reason "radar/MWR fault between the 2023-24 and 2025 gaps"

For years where the Cloudnet Nd is offset against the same aerosol (cloudnet_year_check.py, then a comparison at the
same N(>100 nm)), e.g. Mace Head 2020-21, Hyytiala 2014 and 2022, Norunda 2024. The dropped years are written to the
file's attributes. The quicklook uses the Cloudnet screens (cloud_frac >= 0.5, base <= 2000 m, top <= 3000 m) unless
--ql-args is given, and writes <out>_quicklook.txt/.csv/.png next to the output.
"""
import argparse
import subprocess
import sys

import pandas as pd
import xarray as xr

QL = ["--min-cloud-frac", "0.5", "--max-cloud-base", "2000", "--max-cloud-top", "3000"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("--drop", type=int, nargs="+", default=[], help="years to remove")
    ap.add_argument("--drop-range", nargs=2, action="append", default=[], metavar=("START", "END"),
                    help="remove START..END inclusive (dates, e.g. 2024-01-01 2025-06-30); may be repeated")
    ap.add_argument("--out", required=True)
    ap.add_argument("--reason", default="Cloudnet Nd offset against the same N(>100 nm) (cloudnet_year_check.py)")
    ap.add_argument("--ql-args", nargs=argparse.REMAINDER, default=None, help="quicklook options instead of the Cloudnet screens")
    a = ap.parse_args()
    if not a.drop and not a.drop_range:
        ap.error("give --drop and/or --drop-range")
    ds = xr.open_dataset(a.src).load()
    ds.close()
    t = pd.DatetimeIndex(ds.time.values)
    keep = ~t.year.isin(a.drop)
    for t0, t1 in a.drop_range:
        keep &= ~((t >= pd.Timestamp(t0)) & (t < pd.Timestamp(t1) + pd.Timedelta(days=1)))
    sub = ds.isel(time=keep.nonzero()[0])
    sub.attrs["years_dropped"] = ",".join(map(str, a.drop))
    sub.attrs["periods_dropped"] = ";".join(f"{t0}..{t1}" for t0, t1 in a.drop_range)
    sub.attrs["years_dropped_reason"] = a.reason
    sub.attrs["derived_from"] = a.src
    sub.to_netcdf(a.out)
    print(f"{a.src}: {len(ds.time)} hours -> {a.out}: {int(keep.sum())} hours (dropped {', '.join([*map(str, a.drop), *(f'{t0}..{t1}' for t0, t1 in a.drop_range)])})")
    ql = a.out[:-3] + "_quicklook.txt"
    with open(ql, "w") as fh:
        subprocess.run([sys.executable, "-u", "arm_ena_nd_pnsd.py", "quicklook", a.out, *(a.ql_args or QL)],
                       stdout=fh, stderr=subprocess.STDOUT, check=False)
    for line in open(ql, encoding="utf-8", errors="replace"):
        if line.startswith(("Using", "S(100", "D_Delta")):
            print("  ", line.rstrip())


if __name__ == "__main__":
    main()
