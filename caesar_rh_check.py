#!/usr/bin/env python
"""Does the wing PCASP count more than the cabin UHSAS because particles swell at ambient humidity?

CAESAR (NSF/NCAR C-130, 2024) flew both: the UHSAS (CUHSAS_WYO, dried in the cabin, 61-986 nm) and a wing PCASP
(CS200_RWO, ambient RH). In the below-cloud pairing the PCASP gave N(>100 nm) ~1.4x the UHSAS and D_Delta 154 vs
94 nm. If that is hygroscopic growth on the wing, the PCASP/UHSAS ratio should rise with ambient RH, and the PCASP
spectrum should be shifted to larger sizes rather than scaled.

For every research flight: clear-air seconds (CDP < --clear-nd, +/- 2 s) below --max-alt, averaged to --avg s.
For each block, N(D1-D2) from both probes over the size range both cover (fraction of each bin inside, in log D),
and the median diameter of that part of each spectrum. Printed by RH class:
    ratio of N(150-900 nm) PCASP / UHSAS, ratio of N(>250) and N(>400), and the median-diameter ratio (PCASP / UHSAS)
next to the growth factor of a kappa = 0.3 / 0.6 particle at that RH (Petters & Kreidenweis 2007, no Kelvin term).

    python caesar_rh_check.py                         # data/aircraft/caesar/lrt_rf
    python caesar_rh_check.py --plot                  # also figures/aircraft/caesar_pcasp_uhsas_rh.png
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ncar_reader import _1hz, _edges  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
ap.add_argument("--dir", default="data/aircraft/caesar/lrt_rf")
ap.add_argument("--uhsas", default="CUHSAS_WYO")
ap.add_argument("--pcasp", default="CS200_RWO")
ap.add_argument("--cdp", default="CONCD_LWI")
ap.add_argument("--rh", default="RHUM")
ap.add_argument("--clear-nd", type=float, default=1.0)
ap.add_argument("--max-alt", type=float, default=3000.0)
ap.add_argument("--avg", type=int, default=10, help="s per block")
ap.add_argument("--plot", action="store_true")
a = ap.parse_args()


def n_between(X, e, d1, d2):
    """Number (cm-3) between d1 and d2 (nm) from per-channel concentrations X with edges e (um)."""
    lo, up = e[:-1] * 1000, e[1:] * 1000
    w = np.clip((np.log10(np.minimum(up, d2)) - np.log10(np.maximum(lo, d1))) / np.log10(up / lo), 0, 1)
    return np.nansum(X * w[None, :], axis=1)


def median_d(X, e, d1, d2):
    """Diameter (nm) halving the number between d1 and d2."""
    lo, up = e[:-1] * 1000, e[1:] * 1000
    w = np.clip((np.log10(np.minimum(up, d2)) - np.log10(np.maximum(lo, d1))) / np.log10(up / lo), 0, 1)
    c = np.nancumsum(X * w[None, :], axis=1)
    tot = c[:, -1:]
    k = np.argmax(c >= 0.5 * np.where(tot > 0, tot, np.nan), axis=1)
    return np.sqrt(lo[k] * up[k])


rows = []
for f in sorted(glob.glob(os.path.join(a.dir, "*.nc"))):
    with xr.open_dataset(f) as ds:
        need = [a.uhsas, a.pcasp, a.cdp, a.rh]
        if any(v not in ds for v in need):
            print(f"  {os.path.basename(f)}: missing {[v for v in need if v not in ds]}, skipped")
            continue
        eu, cu = _edges(ds[a.uhsas], ds)
        ep, cp = _edges(ds[a.pcasp], ds)
        U = _1hz(ds[a.uhsas])[:, cu]
        P = _1hz(ds[a.pcasp])[:, cp]
        U[U < 0] = np.nan
        P[P < 0] = np.nan
        nd, rh = _1hz(ds[a.cdp]), _1hz(ds[a.rh])
        alt = _1hz(ds["GGALT"]) if "GGALT" in ds else np.full(len(nd), np.nan)
        t = pd.DatetimeIndex(ds["Time"].values)
    wet = pd.Series(nd >= a.clear_nd, index=t).rolling(5, center=True, min_periods=1).max().to_numpy() > 0
    ok = ~wet & np.isfinite(rh) & (alt < a.max_alt) & np.isfinite(U).any(axis=1) & np.isfinite(P).any(axis=1)
    if ok.sum() < a.avg:
        continue
    d1, d2 = max(eu[0], ep[0]) * 1000, min(eu[-1], ep[-1]) * 1000 * 0.95     # overlap of the two probes
    d1 = max(d1, 150.0)
    df = pd.DataFrame({"rh": rh, "nu": n_between(U, eu, d1, d2), "np": n_between(P, ep, d1, d2),
                       "nu250": n_between(U, eu, 250, d2), "np250": n_between(P, ep, 250, d2),
                       "nu400": n_between(U, eu, 400, d2), "np400": n_between(P, ep, 400, d2),
                       "du": median_d(U, eu, d1, d2), "dp": median_d(P, ep, d1, d2)}, index=t)[ok]
    blk = df.resample(f"{a.avg}s").mean().dropna(subset=["rh", "nu", "np"])
    blk = blk[(blk.nu > 2) & (blk.np > 0)]
    blk["flight"] = os.path.basename(f)[:4]
    rows.append(blk)
    print(f"  {os.path.basename(f)[:4]}: {len(blk)} clear-air blocks of {a.avg} s below {a.max_alt:.0f} m; overlap {d1:.0f}-{d2:.0f} nm")
if not rows:
    sys.exit("No usable blocks.")
B = pd.concat(rows)
bins = [0, 50, 70, 80, 85, 90, 95, 101]
B["cls"] = pd.cut(B.rh.clip(upper=100), bins, right=False)


def gf(rh, kappa):
    s = np.clip(rh / 100.0, 0, 0.995)
    return (1 + kappa * s / (1 - s)) ** (1 / 3)


print(f"\nCAESAR: {len(B)} clear-air blocks on {B.flight.nunique()} flights. PCASP / UHSAS by ambient RH "
      f"(medians; overlap range N; D_med = median diameter of that range):")
print(f"{'RH %':>9} {'n':>5} {'N ratio':>8} {'>250':>6} {'>400':>6} {'D_med ratio':>11} {'gf k0.3':>8} {'gf k0.6':>8}")
for cls, g in B.groupby("cls", observed=True):
    mid = min(np.median(g.rh), 99)
    print(f"{str(cls):>9} {len(g):5d} {np.median(g.np / g.nu):8.2f} {np.median(g.np250 / g.nu250.where(g.nu250 > 0.5)):6.2f} "
          f"{np.median(g.np400 / g.nu400.where(g.nu400 > 0.2)):6.2f} {np.median(g.dp / g.du):11.2f} {gf(mid, 0.3):8.2f} {gf(mid, 0.6):8.2f}")
from scipy.stats import spearmanr  # noqa: E402
r = np.log(B.np / B.nu)
rho = spearmanr(B.rh, r, nan_policy="omit")
lo, hi = B.rh < 70, B.rh >= 90
print(f"\nSpearman(RH, log ratio) = {rho.correlation:.2f} (p = {rho.pvalue:.1g}); median ratio RH < 70 %: "
      f"{np.median((B.np / B.nu)[lo]):.2f} (n={int(lo.sum())}), RH >= 90 %: {np.median((B.np / B.nu)[hi]):.2f} (n={int(hi.sum())})")
print("Reading: a ratio near 1 at low RH that rises with RH, with D_med ratio tracking the growth factor, means the wing "
      "PCASP sees swollen particles; a ratio > 1 already at low RH means a calibration / counting offset instead.")
os.makedirs("results/aircraft", exist_ok=True)
B.to_csv("results/aircraft/caesar_pcasp_uhsas_rh_blocks.csv", float_format="%.4g")
print("Blocks written to results/aircraft/caesar_pcasp_uhsas_rh_blocks.csv")
if a.plot:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0), constrained_layout=True)
    ax[0].scatter(B.rh, B.np / B.nu, s=4, alpha=0.3, color="0.4", label=f"{a.avg}-s blocks")
    med = B.groupby("cls", observed=True).apply(lambda g: pd.Series({"rh": np.median(g.rh), "r": np.median(g.np / g.nu)}))
    ax[0].plot(med.rh, med.r, "o-", color="tab:blue", label="median per RH class")
    ax[0].axhline(1, color="0.6", lw=0.8)
    ax[0].set(yscale="log", xlabel="ambient RH (%)", ylabel="N(150-900 nm), PCASP / UHSAS", title="Number ratio")
    ax[0].legend(frameon=False, fontsize=7)
    medd = B.groupby("cls", observed=True).apply(lambda g: pd.Series({"rh": np.median(g.rh), "r": np.median(g.dp / g.du)}))
    rr = np.linspace(30, 98, 50)
    ax[1].plot(medd.rh, medd.r, "o-", color="tab:blue", label="PCASP / UHSAS median diameter")
    for k, ls in ((0.3, "--"), (0.6, ":")):
        ax[1].plot(rr, gf(rr, k), ls, color="0.3", label=f"growth factor, kappa {k}")
    ax[1].axhline(1, color="0.6", lw=0.8)
    ax[1].set(xlabel="ambient RH (%)", ylabel="diameter ratio", title="Size shift")
    ax[1].legend(frameon=False, fontsize=7)
    os.makedirs("figures/aircraft", exist_ok=True)
    fig.savefig("figures/aircraft/caesar_pcasp_uhsas_rh.png", dpi=200)
    print("Saved figures/aircraft/caesar_pcasp_uhsas_rh.png")
