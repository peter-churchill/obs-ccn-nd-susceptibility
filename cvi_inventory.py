#!/usr/bin/env python
"""Which aircraft campaigns carry CVI information locally? For every folder under data/aircraft/<campaign>/,
one file is opened (NetCDF variables and attributes, or an ICARTT/text header) and searched for CVI, inlet and
enhancement-factor names.

    python cvi_inventory.py [data/aircraft]
"""
import glob
import os
import re
import sys

import xarray as xr

ROOT = sys.argv[1] if len(sys.argv) > 1 else "data/aircraft"
PAT = re.compile(r"cvi|inlet|enhanc|residual", re.I)


def hits_nc(f):
    with xr.open_dataset(f, decode_times=False) as ds:
        names = [v for v in ds.variables if PAT.search(v)]
        names += [f"{v}:{k}" for v in ds.variables for k, x in ds[v].attrs.items()
                  if k in ("long_name", "longname") and PAT.search(str(x)) and v not in names]
    return names


def hits_txt(f):
    out = []
    with open(f, errors="replace") as fh:
        for i, ln in enumerate(fh):
            if i > 400:
                break
            if PAT.search(ln):
                out.append(ln.strip()[:90])
    return out


for camp in sorted(d for d in glob.glob(os.path.join(ROOT, "*")) if os.path.isdir(d)):
    print(f"== {os.path.basename(camp)}")
    found = False
    for sub in sorted({os.path.dirname(f) for f in glob.glob(os.path.join(camp, "**", "*"), recursive=True) if os.path.isfile(f)}):
        files = sorted(glob.glob(os.path.join(sub, "*")))
        f = next((x for x in files if x.endswith((".nc", ".cdf", ".nc4"))), None) or \
            next((x for x in files if x.lower().endswith((".ict", ".txt", ".csv"))), None)
        if f is None:
            continue
        try:
            h = hits_nc(f) if f.endswith((".nc", ".cdf", ".nc4")) else hits_txt(f)
        except Exception as e:                 # noqa: BLE001
            h = [f"(unreadable: {type(e).__name__})"]
        if h:
            found = True
            print(f"  {os.path.relpath(sub, camp)}: {'; '.join(dict.fromkeys(h))[:300]}")
    if not found:
        print("  no CVI / inlet variables found")
