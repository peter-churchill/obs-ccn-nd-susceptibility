#!/usr/bin/env python
"""Rebuild every synthesis aircraft campaign with tighter aerosol-droplet co-location, as a sensitivity build.

    python aircraft_colocate.py --dry-run                       # print the commands
    python aircraft_colocate.py                                 # 20 km, +-15 min  -> <name>_coloc.nc (+ quicklook)
    python aircraft_colocate.py --max-dist 10 --max-dt 600 --tag coloc10
    sbatch aircraft_colocate.sbatch

Each build is rerun from the options it recorded (attributes cloud_dir, aerosol_dir, site, settings; as in
rebuild_aircraft_mean.py) with only --max-dist and --max-dt changed, so everything else (probes, screens, met, the mean
below-cloud spectrum) stays the same. The output sits next to the original as <name>_<tag>.nc with its quicklook, so
aircraft_review.py shows it as an unlisted variant of its campaign. ACTIVATE winter and summer are month subsets of
activate_aircraft.nc: that file is rebuilt once and split by the months of the existing seasonal files.
Prints passes, S(100) and D_Delta before and after for each campaign.
"""
import argparse
import os
import re
import subprocess
import sys

import pandas as pd
import xarray as xr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_s_at_ddelta import SOURCES  # noqa: E402
from cloudnet_lcl import built_file  # noqa: E402

FLAGS = {"activate_stp"}
WINDOW = {"max_dist", "max_dt"}


def synthesis_builds():
    """Built .nc files of the Aircraft SOURCES entries (one per label)."""
    import glob
    out, seen = [], set()
    for csv in sorted(glob.glob("results/aircraft/*_quicklook.csv")):
        p = csv.replace("\\", "/")
        src = next((s for s in SOURCES if re.search(s[0], p)), None)
        if src is None or src[3] != "Aircraft" or src[1] in seen:
            continue
        nc = built_file(p)
        if nc:
            seen.add(src[1])
            out.append((src[1], nc))
    return out


def command(nc, out, a):
    at = xr.open_dataset(nc).attrs
    st = dict(kv.split("=", 1) for kv in at.get("settings", "").split() if "=" in kv)
    cmd = [sys.executable, "-u", "aircraft_build.py", "--cloud-dir", at["cloud_dir"], "--aerosol-dir", at["aerosol_dir"],
           "--site-name", f"{at.get('site', os.path.basename(nc)[:-3])} [{a.tag}: {a.max_dist:g} km, +-{a.max_dt / 60:g} min]",
           "--out", out]
    for k, v in st.items():
        if k in WINDOW or v == "None":
            continue
        if k in FLAGS:
            if v == "True":
                cmd.append("--" + k.replace("_", "-"))
            continue
        cmd += ["--" + k.replace("_", "-"), v]
    return cmd + ["--max-dist", f"{a.max_dist:g}", "--max-dt", f"{a.max_dt:g}"], st


def quicklook(nc):
    txt = nc[:-3] + "_quicklook.txt"
    with open(txt, "w") as fh:
        subprocess.run([sys.executable, "-u", "arm_ena_nd_pnsd.py", "quicklook", nc], stdout=fh, stderr=subprocess.STDOUT)
    return txt


def summary(nc):
    txt = nc[:-3] + "_quicklook.txt"
    if not os.path.exists(txt):
        return "(no quicklook)"
    keep = [ln.strip() for ln in open(txt, encoding="utf-8", errors="replace")
            if ln.startswith(("Using", "S(100", "D_Delta"))]
    return " | ".join(keep) or "(no summary lines)"


def split_activate(full, tag):
    ds = xr.open_dataset(full).load()
    t = pd.DatetimeIndex(ds.time.values)
    for season in ("winter", "summer"):
        ref = f"results/aircraft/activate_{season}.nc"
        if not os.path.exists(ref):
            continue
        with xr.open_dataset(ref) as o:
            months = sorted(set(pd.DatetimeIndex(o.time.values).month))
        sub = ds.isel(time=t.month.isin(months).nonzero()[0])
        sub.attrs["site"] = f"ACTIVATE {season} (months {months}) [{tag}]"
        out = f"results/aircraft/activate_{season}_{tag}.nc"
        sub.to_netcdf(out)
        quicklook(out)
        print(f"  activate_{season}: {sub.sizes['time']} passes")
        print(f"     main:  {summary(ref)}")
        print(f"     {tag}: {summary(out)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-dist", type=float, default=20.0, help="km between pass and aerosol samples")
    ap.add_argument("--max-dt", type=float, default=900.0, help="s, time window for cloud base and aerosol")
    ap.add_argument("--tag", default="coloc")
    ap.add_argument("--only", nargs="*", default=None, help="labels (or start of labels) to rebuild, e.g. HI-SCALE ACE-ENA")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    os.makedirs("logs", exist_ok=True)
    done_activate = False
    for label, nc in synthesis_builds():
        if a.only and not any(label.lower().startswith(x.lower()) for x in a.only):
            continue
        base = nc
        if os.path.basename(nc).startswith("activate_") and os.path.exists("results/aircraft/activate_aircraft.nc"):
            if done_activate:
                continue
            base, done_activate = "results/aircraft/activate_aircraft.nc", True
        out = base[:-3] + f"_{a.tag}.nc"
        try:
            cmd, st = command(base, out, a)
        except KeyError as e:
            print(f"== {label}: {base} records no {e} attribute - cannot rebuild from it, skipped", flush=True)
            continue
        print(f"== {label}: {base} (was {st.get('max_dist', '?')} km, +-{float(st.get('max_dt', 'nan')) / 60:.0f} min)")
        print("   $", " ".join(cmd), flush=True)
        if a.dry_run:
            continue
        log = f"logs/{a.tag}_{os.path.basename(base)[:-3]}.log"
        with open(log, "w") as fh:
            rc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT).returncode
        if rc != 0 or not os.path.exists(out):
            print(f"   !!! build failed, see {log}", flush=True)
            continue
        quicklook(out)
        if base.endswith("activate_aircraft.nc"):
            split_activate(out, a.tag)
        else:
            print(f"   main:  {summary(nc)}")
            print(f"   {a.tag}: {summary(out)}", flush=True)


if __name__ == "__main__":
    main()
