#!/usr/bin/env python
"""Which Cloudnet sites have the droplet effective radius / number product (der), how much, and when.

    python cloudnet_der_inventory.py                 # every site -> results/cloudnet_der_inventory.csv
    python cloudnet_der_inventory.py --product der categorize   # also count categorize days (der can be generated)

For each site in https://cloudnet.fmi.fi/api/sites it asks the files API for the product and reports the number of
days, the total size, the first and last day, and the days per year. Read-only, no login needed.
"""
import argparse
import os
import time

import json
import urllib.parse
import urllib.request

import pandas as pd

API = "https://cloudnet.fmi.fi/api"


def get(path, **params):
    for attempt in range(4):
        try:
            with urllib.request.urlopen(f"{API}/{path}?{urllib.parse.urlencode(params)}", timeout=180) as r:
                return json.load(r)
        except OSError as e:
            if attempt == 3:
                raise
            print(f"   retry {path} {params}: {e}")
            time.sleep(5 * (attempt + 1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--product", nargs="+", default=["der"])
    ap.add_argument("--out", default="results/cloudnet_der_inventory.csv")
    ap.add_argument("--end", default=pd.Timestamp.today().strftime("%Y-%m-%d"))
    a = ap.parse_args()
    sites = pd.DataFrame(get("sites"))
    print(f"{len(sites)} sites in the API")
    rows = []
    for _, s in sites.sort_values("id").iterrows():
        row = dict(site=s["id"], name=s["humanReadableName"], country=s.get("country"), lat=s.get("latitude"),
                   lon=s.get("longitude"), alt_m=s.get("altitude"), tags=",".join(s.get("type") or []))
        found = False
        for p in a.product:
            files = get("files", site=s["id"], product=p, dateFrom="2000-01-01", dateTo=a.end, showLegacy="true")
            best = {}                         # one file per day, current preferred over legacy (cloudnet_download.py)
            for f in files:
                day = f.get("measurementDate")
                if day not in best or (best[day].get("legacy", False) and not f.get("legacy", False)):
                    best[day] = f
            files = list(best.values())
            if not files:
                continue
            found = True
            d = pd.to_datetime([f["measurementDate"] for f in files])
            size = sum(int(f.get("size") or 0) for f in files)
            per_year = pd.Series(d.year).value_counts().sort_index()
            row.update({f"{p}_days": len(set(d)), f"{p}_GB": round(size / 1e9, 3),
                        f"{p}_first": d.min().date(), f"{p}_last": d.max().date(),
                        f"{p}_years": " ".join(f"{y}:{n}" for y, n in per_year.items())})
        if found:
            rows.append(row)
            print(f"  {s['id']:24s} " + "  ".join(f"{p} {row.get(p + '_days', 0):5d} d {row.get(p + '_GB', 0):6.2f} GB"
                                                  f" {row.get(p + '_first', '')}..{row.get(p + '_last', '')}"
                                                  for p in a.product if p + "_days" in row), flush=True)
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    df.to_csv(a.out, index=False)
    p = a.product[0]
    if f"{p}_GB" in df:
        print(f"\n{df[p + '_days'].notna().sum()} sites with {p}: {df[p + '_days'].sum():.0f} days, "
              f"{df[p + '_GB'].sum():.1f} GB. Saved {a.out}")


if __name__ == "__main__":
    main()
