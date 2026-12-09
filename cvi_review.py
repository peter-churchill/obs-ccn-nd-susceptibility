#!/usr/bin/env python
"""One-page look at the in-cloud CVI pairings: residual-number closure and the residual / interstitial spectra.

Top row: residual number per pass (aircraft) or hour (Mt Soledad) against droplet number above the CVI cut,
with the 1:1 line (each droplet above the cut leaves one residual). Aircraft: FIMS residuals (colour) and,
where present, the CVI-side CPC / EF (grey). Bottom row: median dN/dlogDp of residuals and interstitial, with
the interquartile range shaded.

    python cvi_review.py                      # default builds below
    python cvi_review.py --files a.nc b.nc --out figures/cvi_review.png
"""
import argparse
import os
import warnings

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import xarray as xr  # noqa: E402

DEFAULT = ["results/aircraft/ace-ena_aircraft_cvi.nc",
           "results/aircraft/hi-scale_aircraft_cvires_per-bin.nc",
           "results/epcape/epcape_soledad_cvires.nc"]


def g(ds, *names):
    for n in names:
        if n in ds:
            return ds[n].values.astype(float)
    return None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--files", nargs="+", default=DEFAULT)
    p.add_argument("--out", default="figures/cvi_review.png")
    a = p.parse_args()
    files = [f for f in a.files if os.path.exists(f)]
    for f in set(a.files) - set(files):
        print("missing, skipped:", f)
    if not files:
        raise SystemExit("No files found.")
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
    n = len(files)
    fig, ax = plt.subplots(2, n, figsize=(3.6 * n, 6.6), squeeze=False)
    for j, f in enumerate(files):
        ds = xr.open_dataset(f)
        name = ds.attrs.get("site", os.path.basename(f))
        unit = "hour" if "n_res_scans" in ds else "pass"
        nd_cut = g(ds, "Nd_above_cut", "N9_res_scans")
        nres, cpc = g(ds, "N_res"), g(ds, "N_res_cpc")
        a0 = ax[0, j]
        lim = []
        if cpc is not None and np.isfinite(cpc).any():
            ok = np.isfinite(cpc) & np.isfinite(nd_cut) & (cpc > 0) & (nd_cut > 0)
            a0.scatter(nd_cut[ok], cpc[ok], s=10, c="0.6", label=f"CVI CPC / EF ({ok.sum()})", lw=0)
            lim += [nd_cut[ok], cpc[ok]]
        ok = np.isfinite(nres) & np.isfinite(nd_cut) & (nres > 0) & (nd_cut > 0)
        a0.scatter(nd_cut[ok], nres[ok], s=12, c="tab:blue", label=f"SMPS/FIMS residuals ({ok.sum()})", lw=0, alpha=0.8)
        lim += [nd_cut[ok], nres[ok]]
        v = np.concatenate(lim)
        lo, hi = np.nanpercentile(v, 1) / 2, np.nanpercentile(v, 99) * 2
        a0.plot([lo, hi], [lo, hi], "k-", lw=0.8, label="1:1")
        q = np.median(nres[ok] / nd_cut[ok]) if ok.any() else np.nan
        a0.set(xscale="log", yscale="log", xlim=(lo, hi), ylim=(lo, hi),
               xlabel="droplets above CVI cut (cm$^{-3}$)", ylabel="residual number (cm$^{-3}$)")
        name = name.replace("(in-cloud CVI pairing, ", "\n(in-cloud CVI pairing, ")
        a0.set_title(f"{name}\nmedian residual/droplet {q:.2f}, {len(ds.time)} {unit}{'es' if unit == 'pass' else 's'}", fontsize=9, loc="left")
        a0.legend(fontsize=7.5, loc="upper left")
        a1 = ax[1, j]
        D = ds["aerosol_diameter"].values
        for var, col, lab in (("dNdlogDp_res", "tab:blue", "residual"), ("dNdlogDp_int", "tab:orange", "interstitial")):
            x = g(ds, var)
            if x is None or not np.isfinite(x).any():
                continue
            keep = np.isfinite(x).any(axis=1)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                q25, q50, q75 = np.nanpercentile(x[keep], [25, 50, 75], axis=0)
            a1.fill_between(D, np.clip(q25, 1e-2, None), np.clip(q75, 1e-2, None), color=col, alpha=0.2, lw=0)
            a1.plot(D, np.clip(q50, 1e-2, None), color=col, lw=1.5, label=f"{lab} ({keep.sum()} {unit}{'es' if unit == 'pass' else 's'})")
        a1.set(xscale="log", yscale="log", xlabel="diameter (nm)", ylabel="dN/dlogD$_p$ (cm$^{-3}$)")
        a1.set_ylim(bottom=max(a1.get_ylim()[0], 0.1))
        a1.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        a1.set_xticks([t for t in (10, 20, 50, 100, 200, 500) if D.min() * 0.9 <= t <= D.max() * 1.1])
        a1.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
        a1.legend(fontsize=7.5, loc="lower center")
    fig.tight_layout()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    fig.savefig(a.out, dpi=200)
    print("Saved", a.out)


if __name__ == "__main__":
    main()
