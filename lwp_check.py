#!/usr/bin/env python
"""Is the liquid water path (LWP) behind a site's odd droplet numbers? Clear-sky offset and in-cloud LWP per month.

    python cloudnet_download.py download --site norunda --product lwc --start 2019-01-01 --end 2026-12-31 --out data/cloudnet
    python -u lwp_check.py                                  # Norunda, fault period Jan 2024 - Jun 2025 shaded
    python -u lwp_check.py --site hyytiala --drop-range none none --build results/hyytiala/hyytiala_cloudnet_gen.nc

The scaled-Frisch droplet number depends strongly on the LWP. At Norunda the LWP comes from the single 89-GHz passive
channel of the RPG-FMCW-94 radar (there is no separate radiometer), which needs regular calibration.
From the Cloudnet lwc files (one LWP per profile, and lwc_retrieval_status per pixel):
  * clear-sky LWP: profiles with no liquid anywhere in the column (status 0 throughout). It should be ~0; a calibration
    offset shows here directly, independent of the clouds.
  * in-cloud LWP: profiles with liquid retrieved (status 1-3), and separately the synthesis hours of the build
    (cloud_frac >= 0.5, base <= 2000 m, top <= 3000 m).
The hourly table is cached in results/<site>/<site>_lwp_hourly.csv.gz (--refresh to re-read).
Writes figures/sites/<site>_lwp_check.png and results/<site>/<site>_lwp_monthly.csv, and prints the monthly table.
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.ticker

KEPT, DROP = "#3B6FB6", "#E07B00"


def read_hourly(lwc_dir):
    files = sorted(glob.glob(os.path.join(lwc_dir, "*.nc")))
    if not files:
        sys.exit(f"No lwc files in {lwc_dir}; download them first (see the docstring)")
    parts = []
    for k, f in enumerate(files):
        try:
            with xr.open_dataset(f) as ds:
                if "lwp" not in ds or "lwc_retrieval_status" not in ds:
                    continue
                lwp = ds["lwp"].values.astype(float)
                if str(ds["lwp"].attrs.get("units", "kg m-2")).replace(" ", "").startswith("kg"):
                    lwp = lwp * 1000.0                                     # -> g m-2
                st = ds["lwc_retrieval_status"].values
                t = pd.DatetimeIndex(ds["time"].values)
        except (OSError, ValueError) as e:
            print(f"  skipped {os.path.basename(f)}: {e}")
            continue
        clear = (st == 0).all(axis=1) & np.isfinite(lwp)
        liq = np.isin(st, (1, 2, 3)).any(axis=1) & ~(st == 6).any(axis=1) & np.isfinite(lwp)
        df = pd.DataFrame({"lwp_clear": np.where(clear, lwp, np.nan), "lwp_liquid": np.where(liq, lwp, np.nan)}, index=t)
        g = df.groupby(df.index.floor("h"))
        parts.append(pd.DataFrame({"lwp_clear": g.lwp_clear.median(), "n_clear": g.lwp_clear.count(),
                                   "lwp_liquid": g.lwp_liquid.mean(), "n_liquid": g.lwp_liquid.count()}))
        if (k + 1) % 200 == 0:
            print(f"  {k + 1}/{len(files)} files", flush=True)
    return pd.concat(parts).sort_index()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--site", default="norunda")
    ap.add_argument("--lwc-dir", default=None, help="default data/cloudnet/<site>/lwc")
    ap.add_argument("--build", default=None, help="for the synthesis hours; default results/<site>/<site>_cloudnet.nc")
    ap.add_argument("--drop-range", nargs=2, default=["2024-01-01", "2025-06-30"], metavar=("START", "END"))
    ap.add_argument("--min-clear", type=int, default=20, help="clear profiles needed for an hour's clear-sky value")
    ap.add_argument("--refresh", action="store_true")
    a = ap.parse_args()
    lwc_dir = a.lwc_dir or f"data/cloudnet/{a.site}/lwc"
    build = a.build or f"results/{a.site}/{a.site}_cloudnet.nc"
    os.makedirs(f"results/{a.site}", exist_ok=True)
    cache = f"results/{a.site}/{a.site}_lwp_hourly.csv.gz"
    if os.path.exists(cache) and not a.refresh:
        h = pd.read_csv(cache, index_col=0, parse_dates=True)
        print(f"hourly LWP from the cache {cache}: {len(h)} h")
    else:
        h = read_hourly(lwc_dir)
        h.to_csv(cache, float_format="%.4g")
        print(f"hourly LWP: {len(h)} h, cached in {cache}")
    clear = h.lwp_clear.where(h.n_clear >= a.min_clear)

    syn = None
    if os.path.exists(build):
        with xr.open_dataset(build) as b:
            m = (b.cloud_frac.values >= 0.5) & (b.cloud_base_height.values <= 2000) & (b.cloud_top_height.values <= 3000)
            ts = pd.DatetimeIndex(b.time.values[m]).floor("h")
        syn = h.lwp_liquid.reindex(ts)
        print(f"synthesis hours from {build}: {m.sum()} ({syn.notna().sum()} with LWP)")

    r = lambda s: s.resample("MS")
    mon = pd.DataFrame({"clear_hours": r(clear).count(), "clear_median": r(clear).median(),
                        "clear_q25": r(clear).quantile(0.25), "clear_q75": r(clear).quantile(0.75),
                        "liquid_hours": r(h.lwp_liquid).count(), "liquid_median": r(h.lwp_liquid).median()})
    if syn is not None:
        mon["synthesis_hours"] = r(syn).count()
        mon["synthesis_lwp_median"] = r(syn).median()
    mon.to_csv(f"results/{a.site}/{a.site}_lwp_monthly.csv", float_format="%.3g", index_label="month")

    span = None
    if a.drop_range[0] != "none":
        span = (pd.Timestamp(a.drop_range[0]), pd.Timestamp(a.drop_range[1]) + pd.Timedelta(days=1))
    if span:
        inside = (mon.index >= span[0]) & (mon.index < span[1])
        for lab, sel in (("outside", ~inside), ("inside", inside)):
            c = clear[(clear.index >= span[0]) & (clear.index < span[1])] if lab == "inside" else \
                clear[(clear.index < span[0]) | (clear.index >= span[1])]
            print(f"clear-sky LWP {lab} the shaded period: median {c.median():.1f} g m-2, "
                  f"25-75 % {c.quantile(.25):.1f} to {c.quantile(.75):.1f}, {c.count()} h")

    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "legend.fontsize": 7, "legend.frameon": False, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.dpi": 300})
    fig, axs = plt.subplots(2, 1, figsize=(7.2, 4.6), sharex=True, layout="constrained")
    x = mon.index + pd.Timedelta(days=14)
    for ax in axs:
        if span:
            ax.axvspan(*span, color=DROP, alpha=0.10, lw=0)
    ax = axs[0]
    ok = mon.clear_hours >= 10
    ax.vlines(x[ok], mon.clear_q25[ok], mon.clear_q75[ok], color=KEPT, alpha=0.5, lw=2)
    ax.plot(x[ok], mon.clear_median[ok], "o", color=KEPT, ms=3)
    ax.axhline(0, color="0.5", lw=0.8, ls=":")
    ax.set_ylabel("clear-sky LWP, g m$^{-2}$")
    ax.set_title(f"{a.site.title()}: LWP with no liquid in the column (should be ~0); monthly median and 25-75 % of hours",
                 loc="left", fontsize=8)
    ax = axs[1]
    ax.plot(x, mon.liquid_median, "-o", color="0.5", ms=2.5, lw=0.8, label="all hours with liquid")
    if syn is not None:
        ax.plot(x, mon.synthesis_lwp_median, "o", color=KEPT, ms=3.5, label="synthesis hours")
    ax.set(yscale="log", ylabel="in-cloud LWP, g m$^{-2}$")
    plain = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.3g}")
    ax.yaxis.set_major_formatter(plain)
    ax.yaxis.set_minor_formatter(plain)
    ax.legend(loc="upper left", ncols=2)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    for k, ax in enumerate(axs):
        ax.text(-0.01, 1.02, "ab"[k], transform=ax.transAxes, fontweight="bold", fontsize=10, ha="right", va="bottom")
    out = f"figures/sites/{a.site}_lwp_check.png"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    show = mon.copy()
    show.index = show.index.strftime("%Y-%m")
    with pd.option_context("display.width", 200, "display.max_rows", 400):
        print("\n" + show.round(1).to_string())
    print(f"\nSaved {out} and results/{a.site}/{a.site}_lwp_monthly.csv")


if __name__ == "__main__":
    main()
