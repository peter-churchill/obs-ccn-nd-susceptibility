#!/usr/bin/env python
"""Check the below-cloud size distributions in every built aircraft file (results/aircraft/*_aircraft*.nc).

    python aircraft_psd_check.py                  # table + figures/aircraft/aircraft_psd_check.png

Per file (campaign x probe): build time, aerosol statistic (attribute aer_stat if the build wrote it, else 'median?' for
builds from before the 2 Dec 2026 switch to the mean, which have no aer_stat in their settings), passes, measured size range, and three symptoms of a bad spectrum:
  zero_frac    share of (pass, bin) values inside the measured range that are exactly 0  (median of sparse counts)
  flat_frac    share of adjacent bins with identical values                            (box-shaped spectra)
  N100, Ntot   medians over passes, to compare probes on the same campaign (a probe several x off another one reads wrong)
The figure has one panel per campaign: the mean spectrum of each probe (lines) with the 25-75 % range of passes
(shading), log-log. Smooth, overlapping curves = fine; flat tops, drops to zero or a probe far below the others = not.
"""
import glob
import os
import re
from datetime import datetime

import numpy as np
import pandas as pd
import xarray as xr



def main():
    rows, spec = [], {}
    for f in sorted(glob.glob("results/aircraft/*_aircraft*.nc")):
        name = os.path.basename(f)[:-3]
        if re.search(r"_vs_|_quicklook|_test", name):
            continue
        try:
            ds = xr.open_dataset(f)
        except Exception:
            continue
        if "dNdlogDp" not in ds:
            continue
        camp, _, probe = name.partition("_aircraft")
        probe = probe.lstrip("_") or "default"
        d = ds["aerosol_diameter"].values.astype(float)
        x = ds["dNdlogDp"].values.astype(float)
        ok = np.isfinite(x).mean(axis=0) >= 0.5
        xin = x[:, ok]
        mt = datetime.fromtimestamp(os.path.getmtime(f))
        m = re.search(r"aer_stat=(\w+)", ds.attrs.get("settings", ""))
        stat = m.group(1) if m else "median"            # builds before the 2 Dec 2026 switch had no aer_stat setting
        flat = np.isclose(xin[:, 1:], xin[:, :-1]) & (xin[:, 1:] > 0)
        i100 = int(np.argmin(np.abs(ds["diameter"].values - 100))) if "diameter" in ds else None
        n100 = np.nanmedian(ds["CCN"].values[:, i100]) if i100 is not None else np.nan
        rows.append(dict(campaign=camp, probe=probe, built=mt.strftime("%Y-%m-%d %H:%M"), aer_stat=stat, passes=x.shape[0],
                         D_min=d[ok].min() if ok.any() else np.nan, D_max=d[ok].max() if ok.any() else np.nan,
                         zero_frac=np.mean(xin[np.isfinite(xin)] == 0), flat_frac=np.nanmean(flat),
                         N100=n100, Ntot=np.nanmedian(ds["N_tot"].values) if "N_tot" in ds else np.nan))
        with np.errstate(all="ignore"):
            spec[(camp, probe)] = (d[ok], np.nanmean(xin, axis=0), np.nanpercentile(xin, 25, axis=0), np.nanpercentile(xin, 75, axis=0))
    t = pd.DataFrame(rows)
    # probe vs the other probes of the same campaign (median N100 ratio)
    t["N100_vs_others"] = np.nan
    for c, g in t.groupby("campaign"):
        for i, r in g.iterrows():
            o = g.drop(i).N100.dropna()
            if len(o) and np.isfinite(r.N100):
                t.loc[i, "N100_vs_others"] = r.N100 / o.median()
    t["flag"] = np.where(t.aer_stat == "median", "rebuild (median)", "")
    t.loc[t.zero_frac > 0.2, "flag"] += " many zeros"
    t.loc[t.flat_frac > 0.2, "flag"] += " flat bins"
    t.loc[(t.N100_vs_others < 0.5) | (t.N100_vs_others > 2), "flag"] += " N100 off vs other probes"
    os.makedirs("results/aircraft", exist_ok=True)
    t.to_csv("results/aircraft/aircraft_psd_check.csv", index=False, float_format="%.3g")
    with pd.option_context("display.width", 220, "display.max_rows", 100):
        print(t.to_string(index=False, float_format=lambda v: f"{v:.3g}"))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    camps = sorted(t.campaign.unique())
    nc = 4
    nr = int(np.ceil(len(camps) / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(4.2 * nc, 3.3 * nr), squeeze=False)
    cols = plt.get_cmap("tab10")
    for ax, c in zip(axs.flat, camps):
        for j, (_, r) in enumerate(t[t.campaign == c].iterrows()):
            d, m, lo, hi = spec[(c, r.probe)]
            pos = m > 0
            ax.plot(d[pos], m[pos], color=cols(j), lw=1.5, label=f"{r.probe} ({r.aer_stat}, {r.passes})")
            ax.fill_between(d, np.where(lo > 0, lo, np.nan), np.where(hi > 0, hi, np.nan), color=cols(j), alpha=0.15, lw=0)
        ax.set(xscale="log", yscale="log", title=c, xlim=(8, 3000))
        ax.legend(fontsize=6.5, loc="lower left")
        ax.grid(alpha=0.3, which="both", lw=0.4)
    for ax in axs[-1]:
        ax.set_xlabel("D (nm)")
    for ax in axs[:, 0]:
        ax.set_ylabel("dN/dlogD$_p$ (cm$^{-3}$)")
    for ax in list(axs.flat)[len(camps):]:
        ax.set_visible(False)
    fig.suptitle("Below-cloud aerosol per aircraft campaign and probe: mean over passes (line) and 25-75 % range (shading)")
    fig.tight_layout()
    os.makedirs("figures/aircraft", exist_ok=True)
    fig.savefig("figures/aircraft/aircraft_psd_check.png", dpi=130)
    print("Saved results/aircraft/aircraft_psd_check.csv and figures/aircraft/aircraft_psd_check.png")


if __name__ == "__main__":
    main()
