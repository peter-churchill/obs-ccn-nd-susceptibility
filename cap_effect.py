#!/usr/bin/env python
"""How much the 1-3000 cm-3 profile cap changes Cloudnet Nd, per site.

For every <site>_profiles*.csv.gz in --dir (cloudnet_nd_diagnostics.py profile files):
  * share of screened profiles above 3000 cm-3, as generated (N_prof, build screens) and corrected
    (lowest layer x (L_cov/LWP)^2, radiometer days), before the cap;
  * hourly corrected Nd with and without the cap: median hourly Nd, and hours with cloud_frac >= 0.5;
  * with the site's corrected build (<site>_nddiag_corrected.nc: its hours and aerosol), S(100 nm) and D_Delta
    (point estimates, Cloudnet quicklook screens: cloud_frac >= 0.5, base <= 2000 m, top <= 3000 m) with the capped
    and the uncapped hourly Nd on the build's hours. Hours that pass only without the cap have no aerosol in the build
    and are counted, not used.

    python cap_effect.py --dir results/cloudnet_nd_diag --out results/cap_effect.csv
"""
import argparse
import glob
import os
import re
import sys

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from arm_ena_nd_pnsd import susceptibility_table  # noqa: E402

COLS = ["time", "n_ok", "n_ok_prof", "bad_prof", "N_low", "N_prof", "base", "top", "base_prof", "lwp", "L_cov", "mwr"]


def hourly(t, n, keep, base, top, per_hour):
    g = pd.DataFrame({"N": n, "base": base, "top": top})[keep.values].groupby(t[keep.values].dt.floor("h").values)
    return pd.DataFrame({"CDNC": g.N.mean(), "cloud_frac": g.N.size() / per_hour,
                         "base": g.base.median(), "top": g.top.median()})


def stats(b, cdnc, cf):
    m = (cf >= 0.5) & (b.cloud_base_height.values <= 2000) & (b.cloud_top_height.values <= 3000) & np.isfinite(cdnc)
    if m.sum() < 30:
        return np.nan, np.nan, int(m.sum())
    diam = b["diameter"].values
    tab, dd = susceptibility_table(b["CCN"].values[m], cdnc[m], diam, None)
    s100 = float(np.interp(100.0, tab.D_nm, tab.S)) if np.isfinite(tab.S).any() else np.nan
    return s100, float(dd), int(m.sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default="results/cloudnet_nd_diag")
    ap.add_argument("--out", default="results/cap_effect.csv")
    ap.add_argument("--cap", type=float, default=3000.0)
    a = ap.parse_args()
    sites = sorted({re.sub(r"_profiles.*", "", os.path.basename(f)) for f in glob.glob(os.path.join(a.dir, "*_profiles*.csv.gz"))})
    rows = []
    for site in sites:
        fs = sorted(glob.glob(os.path.join(a.dir, f"{site}_profiles*.csv.gz")))
        try:
            p = pd.concat([pd.read_csv(f, usecols=COLS) for f in fs], ignore_index=True).drop_duplicates("time")
        except ValueError as e:
            print(f"{site}: skipped ({e})")
            continue
        for c in ("bad_prof", "mwr"):
            p[c] = p[c].astype(str).str.lower().eq("true")
        t = pd.to_datetime(p.time, format="mixed")
        o = np.argsort(t.values, kind="stable")
        p, t = p.iloc[o].reset_index(drop=True), t.iloc[o].reset_index(drop=True)
        dt = np.median(np.diff(t.values[:2000]).astype("timedelta64[s]").astype(float))
        per_hour = 3600.0 / (dt if 0 < dt < 120 else 30.0)
        b0 = (p.n_ok_prof >= 3) & ~p.bad_prof & (p.base_prof <= 2500) & (p.N_prof >= 1)
        nc = p.N_low * (p.L_cov / p.lwp) ** 2
        c0 = (p.n_ok >= 3) & ~p.bad_prof & p.mwr & (p.lwp > 0) & (p.base <= 2500) & (nc >= 1)
        r = {"site": site, "profiles": len(p), "radiometer_share": round(float(p.mwr.mean()), 3),
             "over_cap_generated_pct": round(100 * float((p.N_prof[b0] > a.cap).mean()), 1) if b0.any() else np.nan,
             "over_cap_corrected_pct": round(100 * float((nc[c0] > a.cap).mean()), 1) if c0.any() else np.nan}
        hc = hourly(t, nc, c0 & (nc <= a.cap), p.base, p.top, per_hour)
        hu = hourly(t, nc, c0, p.base, p.top, per_hour)
        r.update(hours_cf05_capped=int((hc.cloud_frac >= 0.5).sum()), hours_cf05_uncapped=int((hu.cloud_frac >= 0.5).sum()),
                 median_hourly_nd_capped=round(float(hc.CDNC[hc.cloud_frac >= 0.5].median()), 1) if len(hc) else np.nan,
                 median_hourly_nd_uncapped=round(float(hu.CDNC[hu.cloud_frac >= 0.5].median()), 1) if len(hu) else np.nan)
        bf = os.path.join(a.dir, f"{site}_nddiag_corrected.nc")
        if os.path.exists(bf):
            b = xr.open_dataset(bf).load()
            bt = pd.DatetimeIndex(b.time.values)
            for tag, h in (("capped", hc), ("uncapped", hu)):
                hh = h.reindex(bt)
                s100, dd, n = stats(b, hh.CDNC.to_numpy(), hh.cloud_frac.fillna(0).to_numpy())
                r.update({f"S100_{tag}": round(s100, 3), f"DDelta_{tag}": round(dd, 1), f"n_{tag}": n})
            gained = hu.index[(hu.cloud_frac >= 0.5)].difference(hc.index[hc.cloud_frac >= 0.5])
            r["hours_gained_without_aerosol"] = int(len(gained.difference(bt)))
        rows.append(r)
        print(r, flush=True)
    d = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    d.to_csv(a.out, index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(d.to_string(index=False))
    print("Saved", a.out)


if __name__ == "__main__":
    main()
