#!/usr/bin/env python
"""Diagnostics for epcape_lanl_check.py: LANL time base, SMPS empty bins, CPC QC on the CVI.

    python epcape_lanl_diag.py --sems-dir data/epcape_soledad/sems

1. Time offset: fraction of LANL CVI-on 10-s rows that fall in FM-120 cloud (LWC >= 0.05) when the LANL times
   are shifted by -12..+12 h. The CVI is switched on in cloud, so the best lag should be 0 with a high fraction.
2. Same with LANL SMPS N(>100 nm) vs SEMS N(>100 nm) in clear air: log correlation against lag.
3. SMPS bins: finite fraction of each bin (edge bins empty -> N(>D) NaN in cumulative_above).
4. CPC on the CVI: how many rows have a raw value, a _QC value, and what the QC flag says.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from epcape_build import read_fm, read_sems_ccn   # noqa: E402
from epcape_lanl_check import _one, FLAG   # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--lanl-dir", default="data/epcape_lanl")
p.add_argument("--fm", default="data/epcape_soledad/epcape_fm120_5min_compact.csv")
p.add_argument("--sems-dir", default=None)
a = p.parse_args()

fm = read_fm(a.fm)
cloud = (fm.LWC >= 0.05).astype(float)
lags = [-12, -9, -8, -7, -6, -3, -1, 0, 1, 3, 6, 7, 8, 9, 12]

g = pd.read_csv(_one(a.lanl_dir, "*10sec_GCVI*.csv"))
print("GCVI first rows (DateTime vs Epoch):")
print(g[["DateTime[ISO8601]", "Epoch_UTC", FLAG, "Visibility[m]"]].dropna().head(3).to_string(index=False))
tg = pd.to_datetime(g["Epoch_UTC"], unit="s")
on = tg[pd.to_numeric(g[FLAG], errors="coerce") == 1]
print(f"\n1. LANL CVI-on 10-s rows: {len(on)}. Fraction in FM-120 cloud vs shift applied to LANL time:")
for L in lags:
    c = cloud.reindex((on + pd.Timedelta(hours=L)).dt.floor("5min").values)
    print(f"   {L:+3d} h  {np.nanmean(c.to_numpy()):.2f}  (n={int(np.isfinite(c.to_numpy()).sum())})")
vis = pd.to_numeric(g["Visibility[m]"], errors="coerce").to_numpy()
fg = pd.Series(vis < 1000, index=tg)
print("   cross-check, LANL visibility < 1 km vs FM-120 cloud (fraction of LANL fog rows in FM cloud):")
fogt = tg[vis < 1000]
for L in (-8, -7, 0, 7, 8):
    c = cloud.reindex((fogt + pd.Timedelta(hours=L)).dt.floor("5min").values)
    print(f"   {L:+3d} h  {np.nanmean(c.to_numpy()):.2f}")

d = pd.read_csv(_one(a.lanl_dir, "*10min_SMPS*.csv"))
bins = [c for c in d.columns if c.replace(".", "", 1).isdigit()]
X = d[bins].apply(pd.to_numeric, errors="coerce")
fin = np.isfinite(X.to_numpy()).mean(axis=0)
dp = np.array([float(b) for b in bins])
print(f"\n3. SMPS {len(bins)} bins {dp[0]:.1f}-{dp[-1]:.1f} nm; rows with any value {X.notna().any(axis=1).sum()}")
print("   finite fraction, first 5 bins:", np.round(fin[:5], 2).tolist())
print("   finite fraction, last 15 bins:", np.round(fin[-15:], 2).tolist())
print(f"   bins finite in >= 90% of scans: {dp[fin >= 0.9].min():.1f}-{dp[fin >= 0.9].max():.1f} nm" if (fin >= 0.9).any() else "   no bin finite in 90% of scans")

if a.sems_dir:
    t = pd.to_datetime(d["Epoch_UTC"], unit="s")
    keep = dp[(dp >= 100)]
    cols = [b for b in bins if float(b) >= 100]
    e = np.sqrt(dp[1:] * dp[:-1])
    dlog = np.diff(np.log10(np.r_[dp[0] ** 2 / e[0], e, dp[-1] ** 2 / e[-1]]))
    n100 = (X[cols].to_numpy() * dlog[dp >= 100]).sum(axis=1, where=np.isfinite(X[cols].to_numpy()))
    off = pd.to_numeric(d[FLAG], errors="coerce").to_numpy() <= 0.01
    L100 = pd.Series(n100, index=t)[off & (n100 > 0)]
    s = read_sems_ccn(a.sems_dir, np.array([100.0]))
    s = s.iloc[:, 0]
    s = s[(s.index > L100.index.min() - pd.Timedelta("1D")) & (s.index < L100.index.max() + pd.Timedelta("1D"))]
    s10 = s.groupby(s.index.floor("10min")).mean()
    print(f"\n2. LANL SMPS N(>100 nm, CVI off) vs SEMS N(>100 nm), log correlation vs shift applied to LANL time:")
    for L in lags:
        j = pd.concat([L100.rename("l").set_axis(L100.index + pd.Timedelta(hours=L)), s10.rename("s")], axis=1, join="inner").dropna()
        j = j[(j.l > 0) & (j.s > 0)]
        if len(j) > 20:
            print(f"   {L:+3d} h  r {np.corrcoef(np.log(j.l), np.log(j.s))[0, 1]:5.2f}  median LANL/SEMS {np.median(j.l / j.s):.2f}  n={len(j)}")

c = pd.read_csv(_one(a.lanl_dir, "*10sec_CPC*.csv"))
cf = pd.to_numeric(c[FLAG], errors="coerce")
raw = pd.to_numeric(c["NumberConcentration[/cm3]"], errors="coerce")
qcv = pd.to_numeric(c["NumberConcentration[/cm3]_QC"], errors="coerce")
qf = [x for x in c.columns if "ontrol_Flag" in x]
print(f"\n4. CPC rows with CVI on: {(cf == 1).sum()}; raw value finite {raw[cf == 1].notna().sum()}, "
      f"_QC finite {qcv[cf == 1].notna().sum()}; raw median on CVI {raw[cf == 1].median():.1f}, off {raw[cf == 0].median():.1f}")
if qf:
    print("   QC flag values on the CVI:", pd.to_numeric(c.loc[cf == 1, qf[0]], errors="coerce").value_counts(dropna=False).head(5).to_dict())
