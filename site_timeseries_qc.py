#!/usr/bin/env python
"""Time series of a Cloudnet + EBAS site with its gaps and questionable periods (default Norunda).

    python -u site_timeseries_qc.py                                   # Norunda, Jan 2024 - Jun 2025 marked as left out
    python -u site_timeseries_qc.py --build results/hyytiala/hyytiala_cloudnet_gen.nc --name hyytiala \
        --drop-years 2014 2022 --drop-range none none

From the raw inputs as well as the build, so that what is missing is visible and not only what was paired:
  * Cloudnet der: every file in the build's der_dir (attribute), read with cloudnet_build.read_der (same profile screen
    as the build: >= 3 reliable liquid pixels, no drizzle/ice, base <= 2500 m, N 1-3000 cm-3), all hours kept; the
    hourly table is cached in results/<name>/<name>_der_hourly.csv.gz (--refresh to re-read).
  * Size distribution: the EBAS file(s) named in the build's psd_files attribute (found under data/ebas/), every hour.
  * Synthesis hours: cloud_frac >= 0.5, cloud base <= 2000 m, top <= 3000 m, with a size distribution in the same hour.
Panels (one time axis):
  (a) availability per day: der file, valid der hour (any cloud), size distribution (>= 12 h), synthesis hour;
  (b) hourly Nd of the synthesis hours, monthly median; hours with Nd > N_total in orange;
  (c) aerosol, daily median of every hour: N(>100 nm) and N_total;
  (d) Nd / N(>100 nm) per month, median and 25-75 %;
  (e) share of synthesis hours per month with Nd > N_total (droplets cannot outnumber particles).
Years given with --drop-years and the --drop-range period are shaded as left out. Months with fewer than --min-hours synthesis hours are drawn
open in (d) and hatched in (e).
Writes figures/sites/<name>_timeseries_qc.png and results/<name>/<name>_monthly_qc.csv, and prints the monthly table.
"""
import argparse
import glob
import os
import re
import sys

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.ticker

KEPT, DROP, ND_C, PSD_C = "#3B6FB6", "#E07B00", "#08425a", "#6a4fa3"


def load(a):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from cloudnet_build import read_der, read_ebas_psd
    from arm_ena_nd_pnsd import RADII_NM
    b = xr.open_dataset(a.build)
    der_dir = a.der_dir or b.attrs["der_dir"]
    if not os.path.isdir(der_dir):                      # build made elsewhere: same relative layout under data/
        der_dir = os.path.join("data", der_dir.split("/data/", 1)[-1]) if "/data/" in der_dir else der_dir
    psd = a.psd
    if not psd:
        psd = []
        for n in b.attrs.get("psd_files", "").split(";"):
            hits = glob.glob(os.path.join("data", "ebas", "**", n), recursive=True)
            if hits:
                psd.append(hits[0])
            else:
                print(f"  psd file not found under data/ebas: {n}")
    if not psd:
        sys.exit("No size-distribution file; pass --psd")
    b.close()
    der_files = sorted(glob.glob(os.path.join(der_dir, "*_der.nc")))
    days = pd.DatetimeIndex(sorted({pd.Timestamp(m[0]) for f in der_files
                                    if (m := re.findall(r"(\d{8})", os.path.basename(f)))}))
    print(f"der: {len(der_files)} files in {der_dir}, {days.min():%Y-%m-%d} to {days.max():%Y-%m-%d}")
    cache = os.path.join("results", a.name, f"{a.name}_der_hourly.csv.gz")
    if os.path.exists(cache) and not a.refresh:
        nd = pd.read_csv(cache, index_col=0, parse_dates=True)
        print(f"der hourly: {len(nd)} h from the cache {cache}")
    else:
        print("reading every der file (once; cached afterwards) ...", flush=True)
        nd = read_der(der_dir, 3, 2500.0, [1.0, 3000.0], "mean")
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        nd.to_csv(cache, float_format="%.4g")
        print(f"der hourly: {len(nd)} h, cached in {cache}")
    cut_nm = 2.0 * RADII_NM
    ccn, aux, dr = read_ebas_psd(psd, cut_nm)
    i100 = int(np.argmin(abs(cut_nm - 100)))
    aer = pd.DataFrame({"N100": ccn.iloc[:, i100].to_numpy(), "N_tot": aux["N_tot"].to_numpy()}, index=ccn.index)
    print(f"size distribution: {len(aer)} h, {aer.index.min():%Y-%m-%d} to {aer.index.max():%Y-%m-%d}, "
          f"{dr[0]:.0f}-{dr[1]:.0f} nm ({', '.join(os.path.basename(p) for p in psd)})")
    return days, nd, aer


def tables(days, nd, aer, a):
    syn = nd[(nd.cloud_frac >= 0.5) & (nd.cloud_base_height <= 2000) & (nd.cloud_top_height <= 3000)]
    h = syn.join(aer, how="inner")
    h = h[np.isfinite(h.N100) & (h.N100 > 0) & (h.Nd > 0)]
    h["ratio"] = h.Nd / h.N100
    h["impossible"] = h.Nd > h.N_tot
    m = pd.DataFrame({
        "der_days": pd.Series(1, index=days).resample("MS").sum(),
        "der_hours": nd.Nd.resample("MS").size(),
        "psd_days": (aer.N100.notna().resample("D").sum() >= 12).resample("MS").sum(),
        "synthesis_hours": h.Nd.resample("MS").size(),
        "Nd_median": h.Nd.resample("MS").median(),
        "N100_median_all_hours": aer.N100.resample("MS").median(),
        "ratio_median": h.ratio.resample("MS").median(),
        "ratio_q25": h.ratio.resample("MS").quantile(0.25),
        "ratio_q75": h.ratio.resample("MS").quantile(0.75),
        "pct_Nd_gt_Ntot": 100 * h.impossible.resample("MS").mean(),
    })
    full = pd.date_range(min(m.index.min(), days.min()).to_period("M").to_timestamp(), m.index.max(), freq="MS")
    m = m.reindex(full)
    for c in ("der_days", "der_hours", "psd_days", "synthesis_hours"):
        m[c] = m[c].fillna(0).astype(int)
    return syn, h, m


def plot(days, nd, aer, h, m, a, out):
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "legend.fontsize": 7, "legend.frameon": False, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.dpi": 300})
    fig, axs = plt.subplots(5, 1, figsize=(7.2, 9.0), sharex=True, layout="constrained",
                            gridspec_kw={"height_ratios": [0.8, 1.3, 1, 1, 0.9]})
    t0 = min(days.min(), m.index.min()) - pd.Timedelta(days=15)
    t1 = max(days.max(), aer.index.max(), m.index.max()) + pd.Timedelta(days=45)
    spans = [(pd.Timestamp(f"{y}-01-01"), pd.Timestamp(f"{y + 1}-01-01")) for y in a.drop_years]
    if a.drop_range and a.drop_range[0] != "none":
        spans.append((pd.Timestamp(a.drop_range[0]), pd.Timestamp(a.drop_range[1]) + pd.Timedelta(days=1)))
    for ax in axs:
        for s0, s1 in spans:
            ax.axvspan(s0, s1, color=DROP, alpha=0.10, lw=0)
    # (a) availability per day
    ax = axs[0]
    rows = [("der file", days, ND_C),
            ("der hour, any cloud", nd.index.normalize().unique(), ND_C),
            ("size distribution (>= 12 h)", (lambda s: s[s >= 12].index)(aer.N100.notna().resample("D").sum()), PSD_C),
            ("synthesis hour", h.index.normalize().unique(), "0.15")]
    for k, (lab, d, col) in enumerate(rows[::-1]):
        d = pd.DatetimeIndex(d)
        ax.broken_barh([(mdates.date2num(x), 1) for x in d], (k - 0.35, 0.7), color=col, lw=0)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows[::-1]])
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_title(f"{a.label}: data per day (white = missing)", loc="left", fontsize=9)
    # (b) Nd
    ax = axs[1]
    ok = h[~h.impossible]
    ax.plot(ok.index, ok.Nd, ".", ms=1.5, color="0.6", alpha=0.5, label="synthesis hour", rasterized=True)
    ax.plot(h.index[h.impossible], h.Nd[h.impossible], ".", ms=2.2, color=DROP, alpha=0.8,
            label="Nd > N$_{tot}$", rasterized=True)
    med = m.Nd_median.where(m.synthesis_hours >= a.min_hours)     # NaN breaks the line across gaps
    ax.plot(m.index + pd.Timedelta(days=14), med, "-o", color=KEPT, ms=2.5, lw=1, label="monthly median")
    ax.set(yscale="log", ylabel="Nd, cm$^{-3}$")
    ax.legend(loc="upper left", ncols=3, markerscale=2)
    # (c) aerosol
    ax = axs[2]
    d = aer.resample("D").median()
    ax.plot(d.index, d.N_tot, color=PSD_C, lw=0.6, alpha=0.5, label="N$_{tot}$")
    ax.plot(d.index, d.N100, color=PSD_C, lw=0.8, label="N(>100 nm)")
    ax.set(yscale="log", ylabel="aerosol, cm$^{-3}$")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.legend(loc="upper left", ncols=2)
    ax.set_title("daily median of every hour (cloudy or not)", loc="right", fontsize=7, color="0.4")
    # (d) ratio
    ax = axs[3]
    x = m.index + pd.Timedelta(days=14)
    enough = m.synthesis_hours >= a.min_hours
    ax.vlines(x[enough], m.ratio_q25[enough], m.ratio_q75[enough], color=KEPT, alpha=0.5, lw=2)
    ax.plot(x[enough], m.ratio_median[enough], "o", color=KEPT, ms=3)
    few = (~enough) & (m.synthesis_hours > 0)
    ax.plot(x[few], m.ratio_median[few], "o", mfc="none", mec=KEPT, ms=3, label=f"< {a.min_hours} h")
    ax.axhline(1, color="0.5", lw=0.8, ls=":")
    ax.set(yscale="log", ylabel="Nd / N(>100 nm)")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    if few.any():
        ax.legend(loc="upper left")
    # (e) impossible share
    ax = axs[4]
    col = np.where(m.pct_Nd_gt_Ntot > a.flag_pct, DROP, KEPT)
    ax.bar(x[enough], m.pct_Nd_gt_Ntot[enough], width=25, color=col[enough.to_numpy()])
    ax.bar(x[few], m.pct_Nd_gt_Ntot[few], width=25, color="none", edgecolor="0.5", hatch="////", lw=0.5)
    ax.axhline(a.flag_pct, color=DROP, lw=0.8, ls="--")
    ax.set(ylabel="% hours\nNd > N$_{tot}$", ylim=(0, 100))
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.xaxis.set_minor_locator(mdates.MonthLocator((4, 7, 10)))
    ax.set_xlim(t0, t1)
    for k, ax in enumerate(axs):
        ax.text(-0.01, 1.02, "abcde"[k], transform=ax.transAxes, fontweight="bold", fontsize=10, ha="right", va="bottom")
    for s0, s1 in spans:
        axs[1].text(s0 + (s1 - s0) / 2, 1.0, "left out", transform=axs[1].get_xaxis_transform(),
                    ha="center", va="bottom", fontsize=7, color=DROP)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, bbox_inches="tight")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build", default="results/norunda/norunda_cloudnet.nc")
    ap.add_argument("--name", default="norunda")
    ap.add_argument("--label", default=None)
    ap.add_argument("--der-dir", default=None, help="default: the build's der_dir attribute")
    ap.add_argument("--psd", nargs="+", default=None, help="default: the build's psd_files, found under data/ebas/")
    ap.add_argument("--drop-years", type=int, nargs="*", default=[])
    ap.add_argument("--drop-range", nargs=2, default=["2024-01-01", "2025-06-30"], metavar=("START", "END"),
                    help="period shaded as left out (default the Norunda fault period); 'none none' for none")
    ap.add_argument("--min-hours", type=int, default=10)
    ap.add_argument("--flag-pct", type=float, default=20.0, help="%% of hours with Nd > N_tot that marks a month")
    ap.add_argument("--refresh", action="store_true", help="re-read the der files instead of the cache")
    a = ap.parse_args()
    a.label = a.label or a.name.replace("-", " ").title().replace("Hyytiala", "Hyytiälä")
    days, nd, aer = load(a)
    syn, h, m = tables(days, nd, aer, a)
    os.makedirs(os.path.join("results", a.name), exist_ok=True)
    csv = os.path.join("results", a.name, f"{a.name}_monthly_qc.csv")
    m.to_csv(csv, float_format="%.3g", index_label="month")
    out = f"figures/sites/{a.name}_timeseries_qc.png"
    plot(days, nd, aer, h, m, a, out)
    show = m[(m.der_days > 0) | (m.psd_days > 0)].copy()
    show.index = show.index.strftime("%Y-%m")
    cols = ["der_days", "psd_days", "synthesis_hours", "Nd_median", "N100_median_all_hours", "ratio_median", "pct_Nd_gt_Ntot"]
    with pd.option_context("display.width", 200, "display.max_rows", 400):
        print("\n" + show[cols].round(2).to_string())
    print(f"\nder days {len(days)}, hours with any valid der {len(nd)}, synthesis hours {len(h)} "
          f"({h.impossible.mean():.0%} with Nd > N_tot)")
    print(f"Saved {out} and {csv}")


if __name__ == "__main__":
    main()
