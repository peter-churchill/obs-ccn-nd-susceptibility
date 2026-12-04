#!/usr/bin/env python
"""Liquid-water-path offset screen for every Cloudnet source in the synthesis.

    python lwp_offset_qc.py --stage list              # which builds, Cloudnet site ids, date ranges, local LWP files
    python lwp_offset_qc.py --stage download          # login node (internet): Cloudnet lwc files for each build's period
    sbatch lwp_offset_qc.sbatch                       # --stage qc: offsets, screened builds, quicklooks, figures
    python lwp_offset_qc.py --stage qc --sites norunda hyytiala --n-boot 100      # a few sites, quicker

Why: the scaled-Frisch droplet number depends strongly on the LWP. With no liquid in the column the LWP should be ~0;
at Norunda it was 17-150 g m-2 for 14 months (single 89-GHz radar channel), which multiplied Nd. Radome water, snow and
water vapour (single channel) can do the same for shorter periods at any site.

Offset per hour: the median clear-sky LWP (profiles with no liquid in the column; >= 20 per hour) over a centred
--window-h window (default 49 h, >= 3 clear hours in it); hours without enough clear sky nearby have an unknown offset
and are kept (counted in the table). An hour is dropped when |offset| > threshold.
From the Cloudnet lwc product (data/cloudnet/<site>/lwc/); days without an lwc file fall back to categorize files
(data/cloudnet/<site>/categorize*/: lwp and the droplet bit of category_bits), e.g. the generated Mace Head 2008-12 der.

For each source (the synthesis file, and its parent build if it was made with drop_years.py):
  * the quicklook with the source's own screens on: as is, and with the offset screen at --thresholds (10 15 25 g m-2);
  * <stem>_lwpqc.nc at --default-threshold (15) with lwp_offset per hour, and its quicklook (.txt/.csv/.png).
Writes results/lwp_qc/lwp_qc_summary.csv, results/lwp_qc/<site>_lwp_hourly.csv.gz (cache),
figures/synthesis/lwp_offset_overview.png (monthly clear-sky LWP, site x month) and figures/synthesis/lwp_qc_effect.png.
"""
import argparse
import glob
import os
import re
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_s_at_ddelta import SOURCES, SKIP  # noqa: E402

NUM = r"(-?[\d.]+|nan)"
OUT = "results/lwp_qc"


# ------------------------------------------------------------------ sources
def built_file(csv):
    stem = csv[: -len("_quicklook.csv")]
    return stem + ".nc" if os.path.exists(stem + ".nc") else None


def cloudnet_sources():
    out, seen = [], set()
    for csv in sorted(glob.glob("results/**/*_quicklook.csv", recursive=True)):
        p = csv.replace("\\", "/")
        if any(re.search(s, p) for s in SKIP) or "_lwpqc" in p:
            continue
        src = next((s for s in SOURCES if re.search(s[0], p)), None)
        if src is None or src[3] != "Cloudnet" or src[1] in seen:
            continue
        nc = built_file(p)
        if nc is None:
            continue
        seen.add(src[1])
        with xr.open_dataset(nc) as ds:
            der_dir = str(ds.attrs.get("der_dir", ""))
            parent = ds.attrs.get("derived_from")
            t = pd.DatetimeIndex(ds.time.values)
        if parent and not os.path.exists(parent):
            parent = None
        if not der_dir and parent:
            with xr.open_dataset(parent) as ds:
                der_dir = str(ds.attrs.get("der_dir", ""))
        m = re.search(r"cloudnet/([^/]+)/", der_dir.replace("\\", "/") + "/")
        site = m.group(1) if m else None
        out.append(SimpleNamespace(label=src[1], quality=src[4], csv=p, nc=nc, parent=parent, site=site,
                                   start=t.min().normalize(), end=t.max().normalize(), txt=p[:-4] + ".txt"))
    return out


def ql_args(txt):
    """The source's own quicklook screens, read from its .txt (as source_ntot.py does)."""
    s = open(txt, encoding="utf-8", errors="replace").read() if os.path.exists(txt) else ""
    args = []
    m = re.search(r"Using cloud_frac >= ([\d.]+)", s)
    args += ["--min-cloud-frac", m.group(1) if m else "0.5"]
    scr = (re.search(r"Screens applied to every table: (.*)", s) or [None, ""])[1]
    for pat, opt in [(r"Nd error/Nd <= ([\d.]+)", "--max-rel-err"), (r"LWP >= ([\d.]+)", "--min-lwp"),
                     (r"cloud base <= ([\d.]+) m", "--max-cloud-base"), (r"cloud top <= ([\d.]+) m", "--max-cloud-top")]:
        mm = re.search(pat, scr)
        if mm:
            args += [opt, mm.group(1)]
    return args


def quicklook(path, args, n_boot, keep_txt=None):
    out = subprocess.run([sys.executable, "-u", "arm_ena_nd_pnsd.py", "quicklook", path, *args, "--n-boot", str(n_boot)],
                         capture_output=True, text=True, errors="replace").stdout
    if keep_txt:
        open(keep_txt, "w", encoding="utf-8").write(out)
    r = dict(hours=np.nan, S=np.nan, S_lo=np.nan, S_hi=np.nan, DD=np.nan, DD_lo=np.nan, DD_hi=np.nan)
    m = re.search(r"Using [^:]*: (\d+) (?:hours|passes)", out)
    if m:
        r["hours"] = int(m[1])
    m = re.search(rf"S\(100 nm\) = {NUM}\s+95% CI \[{NUM}, {NUM}\]", out)
    if m:
        r.update(S=float(m[1]), S_lo=float(m[2]), S_hi=float(m[3]))
    m = re.search(rf"D_Delta = {NUM} nm\s+95% CI \[{NUM}, {NUM}\]", out)
    if m:
        r.update(DD=float(m[1]), DD_lo=float(m[2]), DD_hi=float(m[3]))
    return r


# ------------------------------------------------------------------ LWP
def _hourly(t, lwp, clear, liq):
    df = pd.DataFrame({"lwp_clear": np.where(clear, lwp, np.nan), "lwp_liquid": np.where(liq, lwp, np.nan)}, index=t)
    g = df.groupby(df.index.floor("h"))
    return pd.DataFrame({"lwp_clear": g.lwp_clear.median(), "n_clear": g.lwp_clear.count(),
                         "lwp_liquid": g.lwp_liquid.mean(), "n_liquid": g.lwp_liquid.count()})


def _gm2(ds):
    v = ds["lwp"].values.astype(float)
    return v * 1000.0 if str(ds["lwp"].attrs.get("units", "kg m-2")).replace(" ", "").startswith("kg") else v


def read_site_lwp(site, start, end):
    sdir = os.path.join("data", "cloudnet", site)
    day = lambda f: (re.findall(r"(\d{8})", os.path.basename(f)) or [None])[0]
    lwc = {day(f): f for f in glob.glob(os.path.join(sdir, "lwc", "*.nc"))}
    cat = {}
    for f in glob.glob(os.path.join(sdir, "categorize*", "*.nc")):
        cat.setdefault(day(f), f)
    days = [d for d in sorted(set(lwc) | set(cat)) if d and start <= pd.Timestamp(d) <= end]
    parts, n_lwc, n_cat = [], 0, 0
    for k, d in enumerate(days):
        f = lwc.get(d) or cat.get(d)
        try:
            with xr.open_dataset(f) as ds:
                if "lwp" not in ds:
                    continue
                lwp, t = _gm2(ds), pd.DatetimeIndex(ds["time"].values)
                if "lwc_retrieval_status" in ds:
                    st = ds["lwc_retrieval_status"].values
                    clear = (st == 0).all(axis=1)
                    liq = np.isin(st, (1, 2, 3)).any(axis=1) & ~(st == 6).any(axis=1)
                    n_lwc += 1
                elif "category_bits" in ds:
                    drop = (ds["category_bits"].values.astype(int) & 1) > 0       # bit 0: liquid droplets
                    clear, liq = ~drop.any(axis=1), drop.any(axis=1)
                    n_cat += 1
                else:
                    continue
        except (OSError, ValueError, KeyError) as e:
            print(f"    skipped {os.path.basename(f)}: {e}")
            continue
        ok = np.isfinite(lwp)
        parts.append(_hourly(t, lwp, clear & ok, liq & ok))
        if (k + 1) % 500 == 0:
            print(f"    {k + 1}/{len(days)} days", flush=True)
    if not parts:
        return None, 0, 0
    h = pd.concat(parts).sort_index()
    return h[~h.index.duplicated()], n_lwc, n_cat


def offset_series(h, window_h, min_clear_profiles=20, min_clear_hours=3):
    c = h.lwp_clear.where(h.n_clear >= min_clear_profiles)
    full = c.reindex(pd.date_range(c.index.min(), c.index.max(), freq="h"))
    return full.rolling(window_h, center=True, min_periods=min_clear_hours).median()


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["list", "download", "qc"], default="list")
    ap.add_argument("--sites", nargs="+", default=None, help="Cloudnet site ids or labels (default all)")
    ap.add_argument("--thresholds", type=float, nargs="+", default=[10, 15, 25])
    ap.add_argument("--default-threshold", type=float, default=15)
    ap.add_argument("--window-h", type=int, default=49)
    ap.add_argument("--n-boot", type=int, default=300)
    ap.add_argument("--refresh", action="store_true", help="re-read the LWP files instead of the caches")
    a = ap.parse_args()
    srcs = cloudnet_sources()
    if a.sites:
        want = {s.lower() for s in a.sites}
        srcs = [s for s in srcs if (s.site or "").lower() in want or s.label.lower() in want
                or s.label.lower().replace("ä", "a") in want]
    os.makedirs(OUT, exist_ok=True)

    if a.stage == "list":
        for s in srcs:
            n = len(glob.glob(f"data/cloudnet/{s.site}/lwc/*.nc")) if s.site else 0
            nc_ = len(glob.glob(f"data/cloudnet/{s.site}/categorize*/*.nc")) if s.site else 0
            print(f"{s.label:26s} {s.quality:9s} site={s.site}  {s.start:%Y-%m-%d}..{s.end:%Y-%m-%d}  "
                  f"lwc files {n}, categorize {nc_}  {s.nc}" + (f"  (parent {s.parent})" if s.parent else ""))
        return

    if a.stage == "download":
        from cloudnet_download import cmd_download
        for s in srcs:
            if not s.site:
                print(f"{s.label}: no Cloudnet site id in the build's der_dir; skipped")
                continue
            st = s.start
            if s.parent:
                with xr.open_dataset(s.parent) as ds:
                    st = min(st, pd.DatetimeIndex(ds.time.values).min().normalize())
            cmd_download(SimpleNamespace(site=s.site, product="lwc", start=f"{st:%Y-%m-%d}",
                                         end=f"{s.end:%Y-%m-%d}", out="data/cloudnet"))
        return

    rows, monthly = [], []
    with tempfile.TemporaryDirectory(dir="results") as tmp:
        for s in srcs:
            print(f"\n=== {s.label} ({s.site})", flush=True)
            if not s.site:
                print("  no Cloudnet site id; skipped")
                continue
            files = [(s.nc, "synthesis")] + ([(s.parent, "full build")] if s.parent else [])
            t0 = min(pd.DatetimeIndex(xr.open_dataset(f).time.values).min() for f, _ in files).normalize()
            cache = os.path.join(OUT, f"{s.site}_lwp_hourly.csv.gz")
            if os.path.exists(cache) and not a.refresh:
                h = pd.read_csv(cache, index_col=0, parse_dates=True)
                n_lwc = n_cat = None
            else:
                h, n_lwc, n_cat = read_site_lwp(s.site, t0 - pd.Timedelta(days=2), s.end + pd.Timedelta(days=2))
                if h is None:
                    print("  no lwc or categorize files with LWP; run --stage download")
                    rows.append(dict(label=s.label, site=s.site, note="no LWP files"))
                    continue
                h.to_csv(cache, float_format="%.4g")
            print(f"  LWP: {len(h)} h" + (f" from {n_lwc} lwc and {n_cat} categorize days" if n_lwc is not None else " (cache)"))
            c = h.lwp_clear.where(h.n_clear >= 20)
            mon = c.resample("MS").median().rename("clear_lwp").to_frame()
            mon["clear_hours"] = c.resample("MS").count()
            mon["label"] = s.label
            monthly.append(mon.reset_index(names="month"))
            off = offset_series(h, a.window_h)
            print(f"  clear-sky LWP: median {c.median():.1f} g m-2, 90th pct of hourly |offset| "
                  f"{off.abs().quantile(0.9):.1f}; months with median > 15: {(mon.clear_lwp.abs() > 15).sum()} of "
                  f"{mon.clear_lwp.notna().sum()}")
            qa = ql_args(s.txt)
            for f, which in files:
                ds = xr.open_dataset(f).load()
                ds.close()
                t = pd.DatetimeIndex(ds.time.values).floor("h")
                o = off.reindex(t).to_numpy()
                base = quicklook(f, qa, a.n_boot)
                rows.append(dict(label=s.label, site=s.site, file=f, which=which, threshold="none",
                                 unknown_offset_frac=float(np.isnan(o).mean()), **base))
                print(f"  {which:10s} as is      {base['hours']:6.0f} h  S {base['S']:.2f} [{base['S_lo']:.2f}, "
                      f"{base['S_hi']:.2f}]  D_Delta {base['DD']:.0f} [{base['DD_lo']:.0f}, {base['DD_hi']:.0f}]", flush=True)
                for thr in a.thresholds:
                    keep = ~(np.abs(o) > thr)                       # unknown offset (NaN) kept
                    sub = ds.isel(time=np.nonzero(keep)[0])
                    sub["lwp_offset"] = ("time", o[keep], {"units": "g m-2",
                                                           "long_name": f"clear-sky LWP, centred {a.window_h}-h median"})
                    sub.attrs.update(lwp_offset_threshold=thr, lwp_offset_window_h=a.window_h, derived_from=f,
                                     lwp_qc_note="hours with |clear-sky LWP offset| > threshold removed (lwp_offset_qc.py)")
                    keep_file = which == "synthesis" and thr == a.default_threshold
                    path = f[:-3] + "_lwpqc.nc" if keep_file else os.path.join(tmp, "q.nc")
                    sub.to_netcdf(path)
                    r = quicklook(path, qa, a.n_boot, keep_txt=path[:-3] + "_quicklook.txt" if keep_file else None)
                    rows.append(dict(label=s.label, site=s.site, file=f, which=which, threshold=thr,
                                     removed_frac=float(1 - keep.mean()), unknown_offset_frac=float(np.isnan(o).mean()), **r))
                    print(f"  {which:10s} |off|<={thr:<4g} {r['hours']:6.0f} h  S {r['S']:.2f} [{r['S_lo']:.2f}, "
                          f"{r['S_hi']:.2f}]  D_Delta {r['DD']:.0f} [{r['DD_lo']:.0f}, {r['DD_hi']:.0f}]  "
                          f"(removed {1 - keep.mean():.0%})", flush=True)
                    if not keep_file:
                        os.remove(path)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "lwp_qc_summary.csv"), index=False, float_format="%.4g")
    if monthly:
        mm = pd.concat(monthly)
        mm.to_csv(os.path.join(OUT, "lwp_clear_monthly.csv"), index=False, float_format="%.3g")
        plot_overview(mm, "figures/synthesis/lwp_offset_overview.png")
    if "S" in df:
        plot_effect(df, a.default_threshold, "figures/synthesis/lwp_qc_effect.png")
    print(f"\nSaved {OUT}/lwp_qc_summary.csv, figures/synthesis/lwp_offset_overview.png, figures/synthesis/lwp_qc_effect.png")


# ------------------------------------------------------------------ figures
def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "legend.fontsize": 7, "legend.frameon": False, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.dpi": 300})
    return plt


def plot_overview(mm, out):
    """Site x month heat map of the monthly median clear-sky LWP (diverging: offsets go both ways around 0)."""
    plt = _style()
    import matplotlib.dates as mdates
    labels = list(dict.fromkeys(mm.label))
    months = pd.date_range(mm.month.min(), mm.month.max(), freq="MS")
    z = np.full((len(labels), len(months)), np.nan)
    for i, lab in enumerate(labels):
        d = mm[(mm.label == lab) & (mm.clear_hours >= 10)].set_index("month").clear_lwp
        z[i] = d.reindex(months).to_numpy()
    fig, ax = plt.subplots(figsize=(7.2, 0.22 * len(labels) + 1.2), layout="constrained")
    x = mdates.date2num(months.append(pd.DatetimeIndex([months[-1] + pd.offsets.MonthBegin()])))
    pc = ax.pcolormesh(x, np.arange(len(labels) + 1), np.ma.masked_invalid(z), cmap="RdBu_r", vmin=-40, vmax=40)
    ax.set_yticks(np.arange(len(labels)) + 0.5, labels)
    ax.invert_yaxis()
    ax.xaxis_date()
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_facecolor("0.93")
    ax.tick_params(axis="y", length=0)
    fig.colorbar(pc, ax=ax, label="clear-sky LWP, g m$^{-2}$", extend="both", shrink=0.9)
    ax.set_title("Monthly median LWP with no liquid in the column (should be ~0; grey = no data)", loc="left", fontsize=9)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, bbox_inches="tight")


def plot_effect(df, thr, out):
    plt = _style()
    d = df[(df.which == "synthesis") & df.threshold.astype(str).isin(["none", str(thr), str(float(thr))])].dropna(subset=["S"])
    labels = list(dict.fromkeys(d.label))
    if not labels:
        return
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 0.25 * len(labels) + 1.2), sharey=True, layout="constrained")
    y = np.arange(len(labels))[::-1]
    for ax, (v, lo, hi, xl) in zip(axs, (("S", "S_lo", "S_hi", "S(100 nm)"), ("DD", "DD_lo", "DD_hi", "D$_\\Delta$, nm"))):
        for k, (case, col, dy) in enumerate((("none", "0.55", 0.15), ("thr", "#3B6FB6", -0.15))):
            for i, lab in enumerate(labels):
                r = d[(d.label == lab) & ((d.threshold.astype(str) == "none") == (case == "none"))]
                if r.empty:
                    continue
                r = r.iloc[0]
                ax.plot([r[lo], r[hi]], [y[i] + dy] * 2, color=col, lw=1.6)
                ax.plot(r[v], y[i] + dy, "o", color=col, ms=3.5,
                        label=("as in the synthesis" if case == "none" else f"|offset| <= {thr:g} g m$^{{-2}}$") if i == 0 else None)
        ax.set_xlabel(xl)
    axs[0].set_yticks(y, labels)
    axs[0].legend(loc="lower right")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, bbox_inches="tight")


if __name__ == "__main__":
    main()
