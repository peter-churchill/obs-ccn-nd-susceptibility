#!/usr/bin/env python
"""Which RACORO sizer is right in the accumulation mode: the Collins DMA or the wing PCASP? (They differ by
1.5-2.3x above 120 nm, which moves D_Delta from 111 to 154 nm.) The on-board CCN counter is the third reference.

CCN at supersaturation s equals N(> D_c) of the dry spectrum for a critical diameter D_c set by s and hygroscopicity
kappa. For each clear-air block (--block s), the CCN count is matched to each sizer's N(>D) to find that sizer's
D_c, and D_c is turned into kappa with kappa-Koehler (Petters & Kreidenweis 2007, sigma 0.072 J m-2, T 298 K):
        kappa = 4 A^3 / (27 D_c^3 ln^2(1 + s/100)),   A = 4 sigma M_w / (R T rho_w) ~ 2.1 nm
The right sizer gives plausible kappa (continental SGP aerosol ~0.1-0.3) that stays about the same across
supersaturations; a sizer that counts too many particles gives too large D_c and too small kappa.

CCN: andrews-ccn_ss flight_ccn_YYYY_MM_DD.csv (29 fields, no header; README on the IOP archive page):
    3 day of year (fractional), 4-7 column 1 setpoint SS / stability / pressure / N_CCN, 8-11 the same for column 2
    (held at 0.2 %), 12 UTC s, 16 / 17 actual SS of columns 1 / 2 (Lance et al. 2006 instrument model), 19 CN_1.
    Uncorrected N_CCN with the model's actual SS; seconds with stability != 1 dropped.
Clear air from the Comstock merged files: Gerber LWC < 0.02 g m-3 and CAS total < 5 cm-3, +/- 10 s.

    python racoro_ccn_check.py               # defaults: data/aircraft/racoro/...
"""
import argparse
import glob
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from racoro_reader import read_merged, read_dma_racoro, read_aerosol_racoro  # noqa: E402
from arm_ena_nd_pnsd import cumulative_above  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
ap.add_argument("--root", default="data/aircraft/racoro")
ap.add_argument("--block", type=int, default=60, help="s per comparison block")
ap.add_argument("--min-s", type=int, default=20, help="stable clear-air CCN seconds needed per block")
a = ap.parse_args()
warnings.simplefilter("ignore", RuntimeWarning)

# ---- CCN ----
parts = []
for f in sorted(glob.glob(os.path.join(a.root, "andrews-ccn_ss", "flight_ccn_*.csv"))):
    d = pd.read_csv(f, header=None, skipinitialspace=True, on_bad_lines="skip")
    if d.shape[1] < 19:
        continue
    d = d.apply(pd.to_numeric, errors="coerce")
    d = d.mask(d.abs() >= 9999)
    t = pd.Timestamp("2009-01-01") + pd.to_timedelta(d[2] - 1, unit="D")
    for col, (iset, istab, inn, iss) in {1: (3, 4, 6, 15), 2: (7, 8, 10, 16)}.items():
        x = pd.DataFrame({"col": col, "ss_set": d[iset].to_numpy(), "stab": d[istab].to_numpy(), "n": d[inn].to_numpy(),
                          "ss": d[iss].to_numpy(), "cn": d[18].to_numpy()}, index=pd.DatetimeIndex(t).round("s"))
        parts.append(x[(x.stab == 1) & (x.n > 0) & (x.ss > 0.05) & (x.ss < 1.2)])
if not parts:
    sys.exit("No CCN files read")
ccn = pd.concat(parts).sort_index()
print(f"CCN: {len(ccn)} stable seconds (column 1 {int((ccn.col == 1).sum())}, column 2 {int((ccn.col == 2).sum())}) on "
      f"{ccn.index.normalize().nunique()} days; actual SS of column 2 median {ccn.ss[ccn.col == 2].median():.3f} % "
      f"(setpoint 0.2 %)")

# ---- clear air, sizers ----
mer = read_merged(os.path.join(a.root, "comstock-merged"))
wet = ((mer.LWC > 0.02) | (mer.Nd_cas_merged > 5)).astype(float).rolling(21, center=True, min_periods=1).max() > 0
clear = ~wet
dma, _, gd = read_dma_racoro(os.path.join(a.root, "collins-dma"), mer, cloud=None)
pc, _, gp = read_aerosol_racoro(os.path.join(a.root, "jonsson-pcasp"), merged_dir=os.path.join(a.root, "comstock-merged"),
                                cloud=None, which="pcasp")
cuts = np.geomspace(20, 600, 140)


def blocks(df):
    k = df.index.floor(f"{a.block}s")
    return df.groupby(k).mean(), df.groupby(k).size()


ok = clear.reindex(ccn.index).fillna(False).to_numpy(bool)
cc = ccn[ok]
dma_b, dma_n = blocks(dma[clear.reindex(dma.index).fillna(False).to_numpy(bool)])
pc_b, pc_n = blocks(pc[clear.reindex(pc.index).fillna(False).to_numpy(bool)])
Nd_dma = pd.DataFrame(cumulative_above(dma_b.to_numpy(), gd, cuts, None), index=dma_b.index)
Nd_pc = pd.DataFrame(cumulative_above(pc_b.to_numpy(), gp, cuts, None), index=pc_b.index)


def dcrit(row, n):
    """Diameter where the cumulative N(>D) (decreasing with D) equals n; NaN if outside the defined range."""
    y = np.asarray(row, float)
    m = np.isfinite(y) & (y > 0)
    if m.sum() < 5 or n > y[m].max() or n < y[m].min():
        return np.nan
    x, y = np.log(cuts[m]), np.log(y[m])
    return float(np.exp(np.interp(np.log(n), y[::-1], x[::-1])))


A = 4 * 0.072 * 0.018015 / (8.314 * 298.15 * 997.0)                      # m


def kappa(dc_nm, ss):
    return 4 * A ** 3 / (27 * (dc_nm * 1e-9) ** 3 * np.log(1 + ss / 100) ** 2)


rows = []
for col in (1, 2):
    c = cc[cc.col == col]
    k = c.index.floor(f"{a.block}s")
    g = c.groupby(k).agg(n=("n", "median"), ss=("ss", "median"), cn=("cn", "median"), m=("n", "size"))
    g = g[g.m >= a.min_s]
    for t0, r in g.iterrows():
        out = dict(time=t0, col=col, ss=r.ss, n_ccn=r.n, cn=r.cn)
        if t0 in Nd_dma.index and dma_n.get(t0, 0) >= a.block // 2:
            out["dc_dma"] = dcrit(Nd_dma.loc[t0], r.n)
            out["n_dma_tot"] = np.nansum(dma_b.loc[t0].to_numpy() * np.gradient(np.log10(gd)))
        if t0 in Nd_pc.index and pc_n.get(t0, 0) >= a.block // 2:
            out["dc_pcasp"] = dcrit(Nd_pc.loc[t0], r.n)
            out["pcasp_above_ccn"] = float(np.nanmax(Nd_pc.loc[t0].to_numpy())) > r.n
            if t0 in Nd_dma.index:
                i150 = int(np.argmin(abs(cuts - 150)))
                out["r150"] = Nd_pc.loc[t0].iloc[i150] / Nd_dma.loc[t0].iloc[i150]
        rows.append(out)
R = pd.DataFrame(rows)
if R.empty:
    sys.exit("No clear-air block matched: check the CCN times against the sizers (printed above).")
for s in ("dma", "pcasp"):
    if f"dc_{s}" in R:
        R[f"kappa_{s}"] = kappa(R[f"dc_{s}"], R.ss)
os.makedirs("results/aircraft", exist_ok=True)
R.to_csv("results/aircraft/racoro_ccn_check_blocks.csv", index=False, float_format="%.4g")

print(f"\n{len(R)} clear-air blocks of {a.block} s with >= {a.min_s} stable CCN seconds "
      f"({int(R['dc_dma'].notna().sum()) if 'dc_dma' in R else 0} matched to the DMA, "
      f"{int(R['dc_pcasp'].notna().sum()) if 'dc_pcasp' in R else 0} to the PCASP)")
if "n_dma_tot" in R:
    q = (R.n_dma_tot / R.cn)[R.cn > 50]
    print(f"DMA integral / CN_1 in the same blocks: median {q.median():.2f} (n={q.notna().sum()})")
if "r150" in R:
    print(f"PCASP / DMA N(>150 nm) in the same blocks: median {R.r150.median():.2f}")
R["ss_cls"] = pd.cut(R.ss, [0.05, 0.15, 0.25, 0.35, 0.5, 0.7, 1.2])
print(f"\n{'SS %':>12} {'n':>5} {'N_CCN':>7} | {'D_c DMA':>8} {'kappa':>6} {'IQR':>11} | {'D_c PCASP':>9} {'kappa':>6} {'IQR':>11} {'PCASP<CCN':>9}")
for cls, g in R.groupby("ss_cls", observed=True):
    def stat(s):
        v = g.get(f"kappa_{s}")
        d = g.get(f"dc_{s}")
        if v is None or v.notna().sum() < 5:
            return f"{'-':>8} {'-':>6} {'-':>11}"
        return (f"{d.median():8.0f} {v.median():6.2f} {v.quantile(.25):5.2f}-{v.quantile(.75):<5.2f}")
    below = (~g.pcasp_above_ccn.astype(bool)).mean() if "pcasp_above_ccn" in g else np.nan
    print(f"{str(cls):>12} {len(g):5d} {g.n_ccn.median():7.0f} | {stat('dma')} | {stat('pcasp'):>27} {below:9.0%}")
print("\nReading: kappa near 0.1-0.3 and steady across SS points to the right sizer. A sizer that counts too many large "
      "particles puts D_c too high and kappa too low; one that counts too few does the opposite. 'PCASP<CCN' is the share "
      "of blocks where the PCASP sees fewer particles above 106 nm than the counter activates (D_c below its range).")
print("Blocks written to results/aircraft/racoro_ccn_check_blocks.csv")
