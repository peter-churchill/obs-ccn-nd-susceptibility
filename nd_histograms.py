#!/usr/bin/env python
"""Histograms of Cloudnet droplet number (Nd) per profile, Hyytiala and ATTO (Campina), from the
cloudnet_nd_diagnostics.py profile files (<dir>/<site>_profiles*.csv.gz, one row per ~30 s profile).

  (a) Nd as Cloudnet generates it: whole-profile scaled Frisch Nd (N_prof), with the build screens
      (>= 3 good liquid pixels, no radar-missed/rain pixels, base <= 2500 m, 1-3000 cm-3), any LWP source.
      Profiles whose LWP comes from the radar's passive channel (no radiometer) are drawn separately (dashed).
  (b) the corrected Nd used in the synthesis: lowest liquid layer x (L_cov / LWP)^2, radiometer days only.
  (c) share of screened profiles above the 3000 cm-3 cap (dropped by the build), as generated and corrected.
  (d) LWP of liquid profiles without precipitation, split by whether a profile within the previous
      --after-rain-h hours had precipitation (max radar reflectivity in the layer >= --rain-dbz; the profile files
      hold liquid-cloud profiles only and no surface rain flag): a radiometer with a wet radome reads high after rain.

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
COLS = ["time", "n_ok", "n_ok_prof", "bad_prof", "N_low", "N_prof", "base", "base_prof", "lwp", "L_cov", "mwr", "n_liq", "zmax_dbz"]


def load(d, site, after_h=2.0, rain_dbz=0.0):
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
    o = np.argsort(t.values, kind="stable")
    p, t = p.iloc[o].reset_index(drop=True), t.iloc[o].reset_index(drop=True)
    built = built.iloc[o].reset_index(drop=True)
    nc, corr = nc.iloc[o].reset_index(drop=True), corr.iloc[o].reset_index(drop=True)
    # share above the cap: same screens without the upper limit
    b0 = (p.n_ok_prof >= 3) & ~p.bad_prof & (p.base_prof <= 2500) & (p.N_prof >= 1)
    c0 = (p.n_ok >= 3) & ~p.bad_prof & p.mwr & (p.lwp > 0) & (p.base <= 2500) & (nc >= 1)
    over = {"as generated": float((p.N_prof[b0] > 3000).mean()), "corrected": float((nc[c0] > 3000).mean())}
    # LWP of non-raining liquid profiles, by time since rain in the column
    wet = p.zmax_dbz >= rain_dbz
    rt = t[wet].values
    k = np.searchsorted(rt, t.values, side="right") - 1
    since = (np.where(k >= 0, (t.values - rt[np.clip(k, 0, None)]) / np.timedelta64(1, "h"), np.inf)
             if len(rt) else np.full(len(t), np.inf))
    if not len(rt):
        print(f"  {site}: no profile reaches {rain_dbz:g} dBZ; nothing counts as after rain")
    liq = (p.n_liq > 0) & ~wet & (p.lwp > 0)
    after = liq & (since <= after_h)
    lwp_after, lwp_dry = p.lwp[after].to_numpy(), p.lwp[liq & ~(since <= after_h)].to_numpy()
    print(f"{site}: {len(fs)} files, {len(p)} profiles {t.min():%Y-%m} to {t.max():%Y-%m}; "
          f"as generated {built.sum()} ({(built & p.mwr).sum()} radiometer, {(built & ~p.mwr).sum()} radar LWP); corrected {corr.sum()}")
    print(f"  above 3000 cm-3: as generated {100 * over['as generated']:.1f}%, corrected {100 * over['corrected']:.1f}%; "
          f"liquid non-raining LWP median {np.median(lwp_dry):.0f} g m-2 (n={len(lwp_dry)}), within {after_h:g} h after rain "
          f"{np.median(lwp_after) if len(lwp_after) else np.nan:.0f} (n={len(lwp_after)})")
    return {"all_mwr": p.N_prof[built & p.mwr].to_numpy(), "all_radar": p.N_prof[built & ~p.mwr].to_numpy(),
            "corr": nc[corr].to_numpy(), "years": f"{t.min():%Y}" + (f"-{t.max():%Y}" if t.max().year != t.min().year else ""), "over": over,
            "lwp_dry": lwp_dry, "lwp_after": lwp_after}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default="results/cloudnet_nd_diag")
    ap.add_argument("--out", default="figures/nd_histograms_hyytiala_atto.png")
    ap.add_argument("--after-rain-h", type=float, default=2.0, help="hours after precipitation for panel d")
    ap.add_argument("--rain-dbz", type=float, default=0.0, help="max layer reflectivity (dBZ) counted as precipitation")
    a = ap.parse_args()
    data = {s: load(a.dir, s, a.after_rain_h, a.rain_dbz) for s, _, _ in SITES}
    bins = np.logspace(0, np.log10(3000), 61)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 6.6))
    ax = axs[0]
    ax[1].sharey(ax[0])
    for s, name, col in SITES:
        d = data[s]
        for x, ls, lab in ((d["all_mwr"], "-", "radiometer LWP"), (d["all_radar"], "--", "radar LWP")):
            if len(x) >= 500:                        # a handful of profiles would dominate the y-scale
                ax[0].hist(x, bins=bins, weights=np.full(len(x), 1 / len(x)), histtype="step", color=col, ls=ls, lw=1.4,
                           label=f"{name}, {lab}: n={len(x):,}, median {np.median(x):.0f}")
        x = d["corr"]
        if len(x):
            ax[1].hist(x, bins=bins, weights=np.full(len(x), 1 / len(x)), histtype="step", color=col, lw=1.4,
                       label=f"{name}, {d['years']}: n={len(x):,}, median {np.median(x):.0f}")
    for k, (axx, title) in enumerate(zip(ax, ("a  Nd as generated (whole profile)",
                                               "b  corrected Nd (radiometer days)"))):
        axx.set_xscale("log")
        axx.set_xlabel("Nd per profile (cm$^{-3}$)")
        axx.set_title(title, loc="left", fontsize=9)
        axx.set_ylim(top=axx.get_ylim()[1] * 1.35)
        axx.legend(fontsize=6.5, loc="upper left")
    ax[0].set_ylabel("fraction of profiles per bin")
    # (c) share above the cap
    axc, axd = axs[1]
    w = 0.38
    for j, (s, name, col) in enumerate(SITES):
        v = [100 * data[s]["over"][k] for k in ("as generated", "corrected")]
        bars = axc.bar(np.arange(2) + (j - 0.5) * w, v, w, color=col, label=name)
        for b_, x in zip(bars, v):
            axc.text(b_.get_x() + b_.get_width() / 2, x, f"{x:.1f}%", ha="center", va="bottom", fontsize=7)
    axc.set_xticks([0, 1], ["as generated", "corrected"])
    axc.set_ylabel("profiles above 3000 cm$^{-3}$ (%)")
    axc.set_title("c  share above the cap (dropped)", loc="left", fontsize=9)
    axc.set_ylim(top=axc.get_ylim()[1] * 1.3)
    axc.legend(fontsize=7, loc="upper right")
    # (d) LWP, non-raining liquid profiles, by time since rain
    lb = np.logspace(0, np.log10(3000), 61)
    for s, name, col in SITES:
        d = data[s]
        for x, ls, lab in ((d["lwp_dry"], "-", f"> {a.after_rain_h:g} h after precip."),
                           (d["lwp_after"], "--", f"<= {a.after_rain_h:g} h after precip.")):
            if len(x):
                axd.hist(x, bins=lb, weights=np.full(len(x), 1 / len(x)), histtype="step", color=col, ls=ls, lw=1.4,
                         label=f"{name}, {lab}: median {np.median(x):.0f}")
    axd.set_xscale("log")
    axd.set_xlabel(f"LWP (g m$^{{-2}}$), liquid profiles < {a.rain_dbz:g} dBZ")
    axd.set_ylabel("fraction of profiles per bin")
    axd.set_title("d  LWP and recent precipitation", loc="left", fontsize=9)
    axd.set_ylim(top=axd.get_ylim()[1] * 1.55)
    axd.legend(fontsize=6.5, loc="upper left")
    fig.tight_layout()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    fig.savefig(a.out, dpi=200)
    print("Saved", a.out)


if __name__ == "__main__":
    main()
