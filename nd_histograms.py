#!/usr/bin/env python
"""Histograms of Cloudnet droplet number (Nd) per profile, Hyytiala and ATTO (Campina), from the
cloudnet_nd_diagnostics.py profile files (<dir>/<site>_profiles*.csv.gz, one row per ~30 s profile).

  (a) Nd as Cloudnet generates it: whole-profile scaled Frisch Nd (N_prof), with the build screens
      (>= 3 good liquid pixels, no radar-missed/rain pixels, base <= 2500 m, 1-3000 cm-3), any LWP source.
      Profiles whose LWP comes from the radar's passive channel (no radiometer) are drawn separately (dashed).
  (b) the corrected Nd used in the synthesis: lowest liquid layer x (L_cov / LWP)^2, radiometer days only.

    python nd_histograms.py --dir results/cloudnet_nd_diag --out figures/nd_histograms_hyytiala_atto.png
"""
import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SITES = [("hyytiala", "Hyytiälä", "#1b6ca8"), ("campina", "ATTO (Campina)", "#d95f02")]
COLS = ["time", "n_ok", "n_ok_prof", "bad_prof", "N_low", "N_prof", "base", "base_prof", "lwp", "L_cov", "mwr"]


def load(d, site):
    fs = sorted(glob.glob(os.path.join(d, f"{site}_profiles*.csv.gz")))
    if not fs and site == "campina":
        fs = sorted(glob.glob(os.path.join(d, "atto_profiles*.csv.gz")))
    if not fs:
        raise SystemExit(f"no {site}_profiles*.csv.gz in {d}")
    p = pd.concat([pd.read_csv(f, usecols=COLS) for f in fs], ignore_index=True).drop_duplicates("time")
    for c in ("bad_prof", "mwr"):
        p[c] = p[c].astype(str).str.lower().eq("true")
    built = (p.n_ok_prof >= 3) & ~p.bad_prof & (p.base_prof <= 2500) & p.N_prof.between(1, 3000)
    nc = p.N_low * (p.L_cov / p.lwp) ** 2
    corr = (p.n_ok >= 3) & ~p.bad_prof & p.mwr & (p.lwp > 0) & (p.base <= 2500) & nc.between(1, 3000)
    t = pd.to_datetime(p.time, format="mixed")
    print(f"{site}: {len(fs)} files, {len(p)} profiles {t.min():%Y-%m} to {t.max():%Y-%m}; "
          f"as generated {built.sum()} ({(built & p.mwr).sum()} radiometer, {(built & ~p.mwr).sum()} radar LWP); corrected {corr.sum()}")
    return {"all_mwr": p.N_prof[built & p.mwr].to_numpy(), "all_radar": p.N_prof[built & ~p.mwr].to_numpy(),
            "corr": nc[corr].to_numpy(), "years": f"{t.min():%Y}-{t.max():%Y}"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default="results/cloudnet_nd_diag")
    ap.add_argument("--out", default="figures/nd_histograms_hyytiala_atto.png")
    a = ap.parse_args()
    data = {s: load(a.dir, s) for s, _, _ in SITES}
    bins = np.logspace(0, np.log10(3000), 61)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True)
    for s, name, col in SITES:
        d = data[s]
        for x, ls, lab in ((d["all_mwr"], "-", "radiometer LWP"), (d["all_radar"], "--", "radar LWP")):
            if len(x):
                ax[0].hist(x, bins=bins, weights=np.full(len(x), 1 / len(x)), histtype="step", color=col, ls=ls, lw=1.4,
                           label=f"{name}, {lab}: n={len(x):,}, median {np.median(x):.0f}")
        x = d["corr"]
        if len(x):
            ax[1].hist(x, bins=bins, weights=np.full(len(x), 1 / len(x)), histtype="step", color=col, lw=1.4,
                       label=f"{name} ({d['years']}): n={len(x):,}, median {np.median(x):.0f}")
    for k, (axx, title) in enumerate(zip(ax, ("a  Nd as generated (whole profile)",
                                               "b  corrected Nd (lowest layer, radiometer days)"))):
        axx.set_xscale("log")
        axx.set_xlabel("Nd per profile (cm$^{-3}$)")
        axx.set_title(title, loc="left", fontsize=9)
        axx.legend(fontsize=7, loc="upper left")
    ax[0].set_ylabel("fraction of profiles per bin")
    fig.tight_layout()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    fig.savefig(a.out, dpi=200)
    print("Saved", a.out)


if __name__ == "__main__":
    main()
