#!/usr/bin/env python
"""Rebuild aircraft files that were built with the old median below-cloud size distribution, using the mean, from the
options each file recorded (attributes cloud_dir, aerosol_dir, site, settings), then rerun its quicklook.

    python rebuild_aircraft_mean.py results/aircraft/ace-ena_aircraft.nc results/aircraft/naames_aircraft.nc ...
    python rebuild_aircraft_mean.py --synthesis          # the median builds the synthesis uses (list below)
    python rebuild_aircraft_mean.py --synthesis --dry-run

The old file is kept as <name>_aermedian.nc (and its quicklook as <name>_aermedian_quicklook.txt). Files already built
with aer_stat=mean are skipped unless --force. For ACTIVATE, the winter and summer files (activate_winter.nc,
activate_summer.nc) are re-split from the rebuilt activate_aircraft.nc by the months found in the old seasonal files,
and the pass counts are printed next to the old ones.
"""
import argparse
import os
import re
import shutil
import subprocess
import sys

import pandas as pd
import xarray as xr

SYNTHESIS = ["results/aircraft/ace-ena_aircraft.nc", "results/aircraft/activate_aircraft.nc",
             "results/aircraft/naames_aircraft.nc", "results/aircraft/camp2ex_aircraft.nc",
             "results/aircraft/oracles_aircraft.nc"]
FLAGS = {"activate_stp"}                       # store_true options


def summary(txt):
    if not os.path.exists(txt):
        return []
    return [ln.rstrip() for ln in open(txt, encoding="utf-8", errors="replace") if ln.startswith(("Using", "S(100", "D_Delta"))]


def quicklook(nc):
    txt = nc[:-3] + "_quicklook.txt"
    with open(txt, "w") as fh:
        subprocess.run([sys.executable, "-u", "arm_ena_nd_pnsd.py", "quicklook", nc], stdout=fh, stderr=subprocess.STDOUT)
    return txt


def command(nc):
    a = xr.open_dataset(nc).attrs
    st = dict(kv.split("=", 1) for kv in a.get("settings", "").split() if "=" in kv)
    cmd = [sys.executable, "-u", "aircraft_build.py", "--cloud-dir", a["cloud_dir"], "--aerosol-dir", a["aerosol_dir"],
           "--site-name", a.get("site", os.path.basename(nc)[:-3]), "--out", nc]
    for k, v in st.items():
        if k == "aer_stat":
            continue
        if k in FLAGS:
            if v == "True":
                cmd.append("--" + k.replace("_", "-"))
            continue
        if v == "None":
            continue
        cmd += ["--" + k.replace("_", "-"), v]
    return cmd + ["--aer-stat", "mean"], st.get("aer_stat", "median")


def resplit_activate(full):
    ds = xr.open_dataset(full).load()
    t = pd.DatetimeIndex(ds.time.values)
    for season in ("winter", "summer"):
        old = f"results/aircraft/activate_{season}.nc"
        if not os.path.exists(old):
            print(f"  no {old}: not re-split")
            continue
        o = xr.open_dataset(old)
        months = sorted(set(pd.DatetimeIndex(o.time.values).month))
        n_old = o.sizes["time"]
        o.close()
        shutil.copy(old, old[:-3] + "_aermedian.nc")
        sub = ds.isel(time=t.month.isin(months).nonzero()[0])
        sub.attrs["site"] = f"ACTIVATE {season} (months {months})"
        sub.to_netcdf(old)
        print(f"  activate_{season}: months {months}; passes {n_old} (median build) -> {sub.sizes['time']} (mean build)")
        old_ql = old[:-3] + "_quicklook.txt"
        if os.path.exists(old_ql):
            shutil.copy(old_ql, old[:-3] + "_aermedian_quicklook.txt")
        before = summary(old[:-3] + "_aermedian_quicklook.txt")
        after = summary(quicklook(old))
        for b, n in zip(before or [""] * len(after), after):
            print(f"     before: {b}\n     now:    {n}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*")
    ap.add_argument("--synthesis", action="store_true", help="rebuild the median builds used by the synthesis")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    files = (SYNTHESIS if a.synthesis else []) + a.files
    os.makedirs("logs", exist_ok=True)
    for nc in files:
        if not os.path.exists(nc):
            print(f"== {nc}: missing"); continue
        cmd, stat = command(nc)
        print(f"== {nc} (built with aer_stat={stat})")
        if stat == "mean" and not a.force:
            print("   already mean: skipped"); continue
        print("   $", " ".join(cmd))
        if a.dry_run:
            continue
        back = nc[:-3] + "_aermedian.nc"
        shutil.copy(nc, back)
        ql = nc[:-3] + "_quicklook.txt"
        if os.path.exists(ql):
            shutil.copy(ql, nc[:-3] + "_aermedian_quicklook.txt")
        log = f"logs/rebuild_{os.path.basename(nc)[:-3]}.log"
        with open(log, "w") as fh:
            rc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT).returncode
        if rc != 0:
            shutil.copy(back, nc)
            print(f"   !!! build failed (old file restored), see {log}")
            continue
        before = summary(nc[:-3] + "_aermedian_quicklook.txt")
        after = summary(quicklook(nc))
        for b, n in zip(before or [""] * len(after), after):
            print(f"   before: {b}\n   now:    {n}")
        if os.path.basename(nc) == "activate_aircraft.nc":
            resplit_activate(nc)


if __name__ == "__main__":
    main()
