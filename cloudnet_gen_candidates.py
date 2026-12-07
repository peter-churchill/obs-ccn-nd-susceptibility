#!/usr/bin/env python
"""Where can we make Cloudnet droplet files ourselves? Days with a Cloudnet categorize file but no der file, that
also have a size distribution nearby.

    python cloudnet_gen_candidates.py                   # all Cloudnet sites, EBAS within 30 km, lev2
    python cloudnet_gen_candidates.py --max-km 50 --levels lev2 lev1.5

The Cloudnet portal publishes the droplet effective radius product (der, which holds N_scaled) for fewer days than
the categorize product it is made from. cloudnet_make_der.py makes der from categorize with CloudnetPy (as done for
ENA 2015-19 and Ascension). For every Cloudnet site this lists:
  cat_days      days with a categorize file
  der_days      days with a portal der file
  gen_days      categorize days without der (what generation would add)
and how many of the gen_days have a size distribution:
  EBAS          level-2 (or --levels) SMPS/DMPS files within --max-km (best station + instrument)
  ARM           SMPS / UHSAS daily files already on disk under data/arm/<site>/ (ARM Cloudnet sites only)
Days are counted from file names and EBAS file periods (not from valid data inside the files), so they are an upper
bound; the build then keeps only liquid-cloud hours that pass the screens. Uses the EBAS catalogue and station-coordinate
cache from ebas_psd_search.py. Writes results/cloudnet_gen_candidates.csv.
"""
import argparse
import glob
import os
import re
import sys

import pandas as pd
import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ebas_psd_search import CN, ebas_catalog, km, parse_ebas, station_coords  # noqa: E402

ARM_DIR = {"arm-sgp": "sgp", "arm-graciosa": "ena", "arm-ascension": "lasic", "arm-bankhead": "bnf", "arm-oliktok": "oli",
           "arm-andoya": "anx", "mosaic": "mos", "arm-nsa": "nsa", "arm-phoenix": "phx"}
DAY = re.compile(r"\.(\d{8})\.\d{6}\.")


def dates(s, site, product):
    f = s.get(f"{CN}/files", params={"site": site, "product": product, "showLegacy": "true",
                                           "dateFrom": "2000-01-01", "dateTo": pd.Timestamp.today().strftime("%Y-%m-%d")}, timeout=300).json()
    return {pd.Timestamp(v["measurementDate"]) for v in f}


def arm_days(code, kind):
    out = set()
    for f in glob.glob(f"data/arm/{code}/{kind}/*.nc"):
        m = DAY.search(os.path.basename(f))
        if m:
            out.add(pd.Timestamp(m.group(1)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-km", type=float, default=30.0)
    ap.add_argument("--levels", nargs="+", default=["lev2"])
    ap.add_argument("--sites", nargs="*", default=None, help="Cloudnet site ids (default: all)")
    a = ap.parse_args()
    s = requests.Session()
    os.makedirs("results", exist_ok=True)

    print("EBAS catalogue ...", flush=True)
    psd = [p for p in (parse_ebas(n) for n in ebas_catalog(s)) if p and p["is_psd"] and p["level"] in {x.lower() for x in a.levels}]
    first = {}
    for p in psd:
        first.setdefault(p["station"], p["file"])
    coords = station_coords(first, "results/ebas_station_coords.csv")

    print("Cloudnet sites ...", flush=True)
    sites = {x["id"]: x for x in s.get(f"{CN}/sites", timeout=60).json()}
    rows = []
    for sid in (a.sites or sorted(sites)):
        x = sites.get(sid)
        if x is None or x.get("latitude") is None:
            continue
        cat = dates(s, sid, "categorize")
        if not cat:
            continue
        der = dates(s, sid, "der")
        gen = cat - der
        row = dict(site=sid, name=x.get("humanReadableName", sid), cat_days=len(cat), der_days=len(der), gen_days=len(gen),
                   gen_first=min(gen).date() if gen else None, gen_last=max(gen).date() if gen else None,
                   ebas_best="", ebas_km=None, gen_with_ebas=0, gen_with_arm_smps=0, gen_with_arm_uhsas=0)
        if gen:
            best = {}
            for p in psd:
                lat, lon, alt, sname = coords.get(p["station"], (float("nan"),) * 4)
                if lat != lat:
                    continue
                d = km(float(x["latitude"]), float(x["longitude"]), lat, lon)
                if d > a.max_km:
                    continue
                key = (p["station"], p["instrument"])
                cov = {g for g in gen if pd.Timestamp(p["start"]) <= g <= pd.Timestamp(p["end"])}
                b = best.setdefault(key, [set(), d])
                b[0] |= cov
            if best:
                (st, ins), (cov, d) = max(best.items(), key=lambda kv: len(kv[1][0]))
                row.update(ebas_best=f"{st}:{ins}", ebas_km=round(d, 1), gen_with_ebas=len(cov))
            if sid in ARM_DIR:
                row["gen_with_arm_smps"] = len(gen & arm_days(ARM_DIR[sid], "smps"))
                row["gen_with_arm_uhsas"] = len(gen & arm_days(ARM_DIR[sid], "uhsas"))
        rows.append(row)
        print(f"  {sid:24s} categorize {len(cat):5d}  der {len(der):5d}  generatable {len(gen):5d}  "
              f"with EBAS {row['gen_with_ebas']:5d}  ARM SMPS {row['gen_with_arm_smps']:4d}  ARM UHSAS {row['gen_with_arm_uhsas']:4d}",
              flush=True)
    t = pd.DataFrame(rows)
    t["best_gain"] = t[["gen_with_ebas", "gen_with_arm_smps", "gen_with_arm_uhsas"]].max(axis=1)
    t = t.sort_values("best_gain", ascending=False)
    t.to_csv("results/cloudnet_gen_candidates.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_rows", 200):
        print("\nSites where generating der adds days with a size distribution:")
        print(t[t.best_gain > 0][["site", "der_days", "gen_days", "gen_first", "gen_last", "ebas_best", "ebas_km",
                                  "gen_with_ebas", "gen_with_arm_smps", "gen_with_arm_uhsas"]].to_string(index=False))
    print("\nAll sites in results/cloudnet_gen_candidates.csv")


if __name__ == "__main__":
    main()
