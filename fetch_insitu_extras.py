#!/usr/bin/env python
"""Download and inventory two public in-cloud datasets (run on the Arrhenius LOGIN node: needs internet).

    python fetch_insitu_extras.py            # download (existing files skipped) + inventory
    python fetch_insitu_extras.py --inventory-only

  helmos   CALISHTO, Mt Helmos (HAC)2 station, Greece, Oct-Nov 2021: data behind Foskinis et al. (2024, ACP 24, 9827),
           EnviDat doi:10.16904/envidat.537 (Excel files; PVM-100 droplet number, MPSS, CCN expected)
           -> data/insitu/helmos_calishto/
  pace     PaCE 2022, Pallas, Finland, 19-26 Sep 2022: MPCK+ kite, FCDP droplet number and size distribution
           (Bagheri et al., ESSD preprint essd-2025-112), Zenodo doi:10.5281/zenodo.14938135 (NetCDF)
           -> data/insitu/pallas_pace2022/
The inventory prints, per file, the sheets/variables, their columns or dimensions, row counts and time range, so we can
see whether there is an hourly (or finer) time series of Nd and aerosol, or only per-figure data.
Reading .xls needs xlrd (pip install xlrd) and .xlsx needs openpyxl.
"""
import argparse
import glob
import os
import sys

import requests

SETS = {
    "helmos": ("data/insitu/helmos_calishto", "envidat", "data-for"),
    "pace": ("data/insitu/pallas_pace2022", "zenodo", "14938135"),
}


def files_envidat(pkg):
    r = requests.get("https://www.envidat.ch/api/action/package_show", params={"id": pkg}, timeout=120)
    r.raise_for_status()
    d = r.json()["result"]
    print(f"  {d['title']}  | licence: {d.get('license_title')}")
    return [(os.path.basename(x["url"].split("?")[0]) or x["id"], x["url"]) for x in d["resources"]]


def files_zenodo(rec):
    r = requests.get(f"https://zenodo.org/api/records/{rec}", timeout=120)
    r.raise_for_status()
    d = r.json()
    print(f"  {d['metadata']['title']}  | licence: {d['metadata'].get('license', {}).get('id')}")
    return [(f["key"], f["links"]["self"]) for f in d["files"]]


def download(name):
    out, kind, ident = SETS[name]
    os.makedirs(out, exist_ok=True)
    print(f"== {name}")
    try:
        files = files_envidat(ident) if kind == "envidat" else files_zenodo(ident)
    except Exception as e:
        print(f"  !!! listing failed: {e}")
        return
    for fn, url in files:
        dest = os.path.join(out, fn)
        if os.path.exists(dest) and os.path.getsize(dest) > 0:
            print(f"  have {fn}")
            continue
        try:
            with requests.get(url, stream=True, timeout=600) as r:
                r.raise_for_status()
                with open(dest + ".part", "wb") as fh:
                    for chunk in r.iter_content(1 << 20):
                        fh.write(chunk)
            os.replace(dest + ".part", dest)
            print(f"  got  {fn} ({os.path.getsize(dest) / 1e6:.1f} MB)")
        except Exception as e:
            print(f"  !!! {fn}: {e}")


def inventory(name):
    import pandas as pd
    out = SETS[name][0]
    print(f"\n######## {name}: {out}")
    for f in sorted(glob.glob(os.path.join(out, "**", "*"), recursive=True)):
        if os.path.isdir(f) or f.endswith(".part"):
            continue
        ext = os.path.splitext(f)[1].lower()
        print(f"\n-- {os.path.relpath(f, out)} ({os.path.getsize(f) / 1e6:.2f} MB)")
        try:
            if ext in (".xls", ".xlsx"):
                for sh, df in pd.read_excel(f, sheet_name=None, header=None).items():
                    df = df.dropna(how="all").dropna(axis=1, how="all")
                    print(f"   sheet '{sh}': {df.shape[0]} rows x {df.shape[1]} cols")
                    for i in range(min(3, len(df))):
                        print("     ", [str(v)[:22] for v in df.iloc[i].tolist()[:14]])
            elif ext in (".nc", ".nc4", ".cdf"):
                import xarray as xr
                with xr.open_dataset(f) as ds:
                    tv = next((v for v in ds.variables if "time" in v.lower()), None)
                    if tv is not None and ds[tv].size:
                        print(f"   time {str(ds[tv].values.min())[:19]} to {str(ds[tv].values.max())[:19]} ({ds[tv].size})")
                    for v in list(ds.data_vars)[:60]:
                        print(f"   {v:40s} {str(ds[v].dims):30s} {ds[v].attrs.get('units', '')}  {ds[v].attrs.get('long_name', '')[:50]}")
            elif ext in (".csv", ".txt", ".dat"):
                with open(f, errors="replace") as fh:
                    for _ in range(5):
                        print("    ", fh.readline().rstrip()[:160])
            else:
                print("   (not inspected)")
        except Exception as e:
            print(f"   !!! could not read: {type(e).__name__}: {e}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", nargs="+", default=list(SETS), choices=list(SETS))
    ap.add_argument("--inventory-only", action="store_true")
    a = ap.parse_args()
    for s in a.sets:
        if not a.inventory_only:
            download(s)
    for s in a.sets:
        inventory(s)


if __name__ == "__main__":
    sys.exit(main())
