#!/usr/bin/env python
"""One review page per remote-sensing site (ARM NDROP and Cloudnet): the susceptibility profile and what it rests on.

    python site_review.py --list                     # sites and the builds that belong to each
    python site_review.py                            # every site -> figures/site_review/<site>.png + all_sites.pdf
    python site_review.py --sites LASIC Hyytiala --n-boot 100

A site is the part of the SOURCES label before " (": LASIC (SMPS), LASIC (UHSAS) and LASIC (Cloudnet, SMPS) share
one page; SAME_PLACE joins co-located stations (Kenttarova with Pallas, Zeppelin with Ny-Alesund), and the ground
in-situ build there is drawn as the reference. Builds are found as in cloudnet_lcl.sources() (quicklook CSV -> built .nc), parked ones included.
The MAIN build of a page is the remote-sensing build first by quality (robust > moderate > slope only > low > parked), then most hours.

Screens as in the synthesis quicklooks: cloud_frac >= 0.5, cloud base <= 2000 m, cloud top <= 3000 m, and for
NDROP builds, Nd error/Nd <= 0.5 (as in every NDROP synthesis quicklook).

Page layout
  Row 1  the site's profile: S(D) with 95 % day-block CI (main build) and S(D) of the other builds; Pearson r(D);
         delta(D) = mean log Nd - mean log N(>D) with D_Delta and its CI.
  Row 2  robustness of the main build's profile:
         (a) S(D) for cloud_frac >= 0.5 / 0.7 / 0.9
         (b) S(D) leaving out one year at a time (years with >= 30 h)
         (c) delta(D) for all of the above: how far D_Delta moves
         (d) S(D) for coupled / decoupled hours, low / high cloud base, and the LWP-screened build if one exists
  Row 3  what the numbers rest on:
         (e) hours per month, each build
         (f) log10(Nd / N100) per build, with the share of hours where Nd > N_total
         (g) cloud base - surface LCL (NDROP: ARM met in the file; Cloudnet: *_lcl_v2.csv from cloudnet_lcl.py)
         (h) summary numbers and the current quality rating with its SOURCES comment
Writes figures/site_review/<site>.png, figures/site_review/all_sites.pdf and results/site_review/summary.csv
(one row per build). Missing inputs are noted on the page, never recomputed.
"""
import argparse
import os
import re
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from arm_ena_nd_pnsd import _base_mask, bootstrap_by_day, susceptibility_table, _ci  # noqa: E402
from cloudnet_lcl import COUPLED_DZ, built_file  # noqa: E402
from plot_s_at_ddelta import SOURCES, skipped  # noqa: E402

QUAL_ORDER = ["robust", "moderate", "slope only", "Nd unverified", "low", "parked"]
COLS = ["k", "tab:orange", "tab:green", "tab:purple", "tab:brown"]


# sources at the same place share a page (Kenttarova Cloudnet sits at the Pallas station; Zeppelin at Ny-Alesund)
SAME_PLACE = {"Kenttarova": "Pallas", "Zeppelin": "Ny-Alesund"}
METHODS = ("Cloudnet", "Ground NDROP", "Ground in situ")   # in situ only as a reference on a remote-sensing page


def site_of(label):
    s = label.split(" (")[0].strip()
    return SAME_PLACE.get(s, s)


def screens(src):
    """The synthesis quicklook screens for this build."""
    relerr = src["method"] == "Ground NDROP"          # all NDROP synthesis quicklooks use Nd error/Nd <= 0.5
    return SimpleNamespace(max_rel_err=0.5 if relerr else None, min_lwp=None, max_cloud_base=2000.0,
                           max_cloud_top=3000.0, max_sza=None, coupled_only=False, dz_coupled=COUPLED_DZ,
                           file=src["nc"], latlon=None)


def source_comments():
    """SOURCES comment per label, read from plot_s_at_ddelta.py (the text after '#')."""
    out = {}
    try:
        for line in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "plot_s_at_ddelta.py"),
                         encoding="utf-8"):
            m = re.match(r'\s*\(r"[^"]+",\s*"([^"]+)",.*?\)\s*,?\s*(#\s*(.*))?$', line)
            if m:
                out[m.group(1)] = (m.group(3) or "").strip()
    except OSError:
        pass
    return out


def load(src, min_cf):
    """Screened arrays of one build; None if nothing passes."""
    with xr.open_dataset(src["nc"]) as ds:
        args = screens(src)
        base, cf, notes = _base_mask(ds, args)
        m = base & (cf >= min_cf)
        t = pd.DatetimeIndex(ds.time.values)
        d = dict(diam=ds["diameter"].values, ccn_all=ds["CCN"].values, y_all=ds["CDNC"].values, cf=cf, base=base,
                 times=t.values, notes=notes, attrs=dict(ds.attrs),
                 ntot=ds["N_tot"].values if "N_tot" in ds else None,
                 cbh=ds["cloud_base_height"].values if "cloud_base_height" in ds else None,
                 dz=ds["decoupling_dz"].values if "decoupling_dz" in ds else None)
    if d["dz"] is None and src["method"] == "Cloudnet":
        lcl = src["nc"][:-3] + "_lcl_v2.csv"
        if os.path.exists(lcl):
            c = pd.read_csv(lcl, index_col=0, parse_dates=True)
            c = c[~c.index.duplicated()]
            d["dz"] = c["decoupling_dz"].reindex(t.floor("h")).to_numpy()
    d["m"] = m
    return d if m.sum() >= 20 else None


def profile(d, mask):
    tab, dd = susceptibility_table(d["ccn_all"][mask], d["y_all"][mask], d["diam"])
    return tab, dd


def sources_by_site(only, all_methods=False):
    """Remote-sensing builds (Cloudnet, Ground NDROP) grouped by site, parked ones included."""
    import glob
    by, seen = {}, set()
    for csv in sorted(glob.glob("results/**/*_quicklook.csv", recursive=True)):
        p = csv.replace("\\", "/")
        if skipped(p) or "_lwpqc" in p:
            continue
        src = next((s for s in SOURCES if re.search(s[0], p)), None)
        if src is None or src[3] not in METHODS + (("Ship in situ",) if all_methods else ()) or src[1] in seen:
            continue
        nc = built_file(p)
        if nc is None:
            continue
        seen.add(src[1])
        by.setdefault(site_of(src[1]), []).append(dict(label=src[1], regime=src[2], method=src[3], quality=src[4],
                                                       nc=nc, csv=p))
    if not all_methods:                                                  # remote-sensing pages only
        by = {k: v for k, v in by.items() if any(s["method"] != "Ground in situ" for s in v)}
    if only:
        want = {x.lower() for x in only}
        by = {k: v for k, v in by.items() if k.lower() in want}
    return by


def review_site(site, srcs, a, comments):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, NullFormatter, ScalarFormatter

    loaded = []
    for s in srcs:
        try:
            d = load(s, a.min_cf)
        except (OSError, KeyError, ValueError) as e:
            print(f"  {s['label']}: cannot read {s['nc']} ({e})")
            continue
        if d is None:
            print(f"  {s['label']}: fewer than 20 hours pass the screens")
            continue
        loaded.append((s, d))
    if not loaded:
        return None, []
    loaded.sort(key=lambda sd: (sd[0]["method"] == "Ground in situ",          # the remote-sensing build is reviewed
                                QUAL_ORDER.index(sd[0]["quality"]) if sd[0]["quality"] in QUAL_ORDER else 9,
                                -sd[1]["m"].sum()))
    s0, d0 = loaded[0]
    m0 = d0["m"]
    diam = d0["diam"]
    t0 = pd.DatetimeIndex(d0["times"])
    i100 = int(np.argmin(np.abs(diam - 100)))

    tab0, dd0 = profile(d0, m0)
    sb, db = bootstrap_by_day(d0["times"][m0], d0["ccn_all"][m0], d0["y_all"][m0], diam, a.n_boot)
    ci = np.array([_ci(sb[:, i]) for i in range(len(diam))])
    dd_lo, dd_hi = _ci(db)

    fig = plt.figure(figsize=(14, 10.5))
    gs = fig.add_gridspec(3, 4, height_ratios=[1.15, 1, 1], hspace=0.45, wspace=0.32)
    ax_s, ax_r, ax_d = fig.add_subplot(gs[0, 0:2]), fig.add_subplot(gs[0, 2]), fig.add_subplot(gs[0, 3])
    ax_cf, ax_yr, ax_dv, ax_rg = (fig.add_subplot(gs[1, i]) for i in range(4))
    ax_cov, ax_rat, ax_dz, ax_txt = (fig.add_subplot(gs[2, i]) for i in range(4))
    xaxes = [ax_s, ax_r, ax_d, ax_cf, ax_yr, ax_dv, ax_rg]

    # ---- row 1: the profile
    ax_s.fill_between(diam, ci[:, 0], ci[:, 1], color="0.85", lw=0, label="95% day-block CI")
    rows = []
    for k, (s, d) in enumerate(loaded):
        tab, dd = (tab0, dd0) if k == 0 else profile(d, d["m"])
        lab = f"{s['label']} [{s['quality']}], {int(d['m'].sum())} h"
        insitu = s["method"] == "Ground in situ"
        kw = dict(color="tab:blue" if insitu else COLS[k % len(COLS)], lw=2.0 if k == 0 or insitu else 1.2,
                  ls="-" if k == 0 else (":" if insitu else "--"), label=lab + (" — in-situ reference" if insitu else ""))
        ax_s.plot(diam, tab.S, **kw)
        ax_r.plot(diam, tab.r, **kw)
        ax_d.plot(diam, tab.delta_dex, **kw)
        y, x100 = d["y_all"][d["m"]], d["ccn_all"][d["m"], i100]
        ntot = d["ntot"][d["m"]] if d["ntot"] is not None else None
        rows.append(dict(site=site, label=s["label"], method=s["method"], quality=s["quality"], main=k == 0,
                         hours=int(d["m"].sum()), days=pd.DatetimeIndex(d["times"][d["m"]]).normalize().nunique(),
                         first=f"{pd.DatetimeIndex(d['times'][d['m']]).min():%Y-%m}",
                         last=f"{pd.DatetimeIndex(d['times'][d['m']]).max():%Y-%m}",
                         S100=tab.S[i100], S_min_50_200=np.nanmin(tab.S[(diam >= 50) & (diam <= 200)]),
                         S_max_50_200=np.nanmax(tab.S[(diam >= 50) & (diam <= 200)]), D_Delta=dd,
                         Nd_median=np.nanmedian(y), N100_median=np.nanmedian(x100),
                         Nd_over_N100_median=np.nanmedian(y / x100),
                         pct_Nd_gt_Ntot=100 * np.nanmean(y > ntot) if ntot is not None else np.nan,
                         file=s["nc"]))
    ax_s.axhline(0, color="0.6", lw=0.8)
    ax_s.set_ylabel("susceptibility S")
    ax_s.set_title("S(D), main build with 95% CI", loc="left", fontsize=9)
    ax_r.set_title("r(D)", loc="left", fontsize=9)
    ax_d.set_title("closure offset; D_Δ dotted", loc="left", fontsize=9)
    ax_s.legend(fontsize=7, frameon=False, loc="best")
    ax_r.set_ylabel("Pearson r (bin medians)")
    ax_d.axhline(0, color="0.6", lw=0.8)
    ax_d.set_ylabel("mean log Nd − mean log N(>D), dex")
    if np.isfinite(dd0):
        for ax in (ax_s, ax_r, ax_d):
            ax.axvline(dd0, color="tab:blue", lw=0.8, ls=":")
        if np.isfinite(dd_lo):
            ax_d.axvspan(dd_lo, dd_hi, color="tab:blue", alpha=0.12, lw=0)

    # ---- row 2: robustness of the main build
    variants = []                                                          # (axis for S, label, mask, colour)
    for thr, c in ((0.5, "k"), (0.7, "tab:blue"), (0.9, "tab:cyan")):
        mk = d0["base"] & (d0["cf"] >= thr)
        if mk.sum() >= 30:
            variants.append((ax_cf, f"cloud_frac ≥ {thr} ({mk.sum()} h)", mk, c))
    years = pd.Series(t0[m0].year).value_counts()
    ycols = plt.cm.viridis(np.linspace(0, 0.95, max(len(years), 1)))
    for yr, c in zip(sorted(years.index), ycols):
        mk = m0 & (t0.year != yr)                                          # drop one year, keep the rest
        if len(years) > 1 and mk.sum() >= 30:
            variants.append((ax_yr, f"without {yr} ({mk.sum()} h left)", mk, c))
    if d0["dz"] is not None and np.isfinite(d0["dz"]).any():
        for lab, sel, c in (("coupled", d0["dz"] <= COUPLED_DZ, "tab:green"), ("decoupled", d0["dz"] > COUPLED_DZ, "tab:red")):
            mk = m0 & sel
            if mk.sum() >= 30:
                variants.append((ax_rg, f"{lab} ({mk.sum()} h)", mk, c))
    if d0["cbh"] is not None:
        med = np.nanmedian(d0["cbh"][m0])
        for lab, sel, c in ((f"base ≤ {med:.0f} m", d0["cbh"] <= med, "tab:olive"), (f"base > {med:.0f} m", d0["cbh"] > med, "tab:gray")):
            mk = m0 & sel
            if mk.sum() >= 30:
                variants.append((ax_rg, f"{lab} ({mk.sum()} h)", mk, c))
    dds = {}
    for ax, lab, mk, c in variants:
        tab, dd = profile(d0, mk)
        ax.plot(diam, tab.S, color=c, lw=1.1, label=lab)
        ax_dv.plot(diam, tab.delta_dex, color=c, lw=0.8, alpha=0.8)
        dds[lab] = dd
    lq = s0["nc"][:-3] + "_lwpqc.nc"
    if os.path.exists(lq):
        try:
            dq = load(dict(s0, nc=lq), a.min_cf)
            if dq is not None:
                tab, dd = profile(dq, dq["m"])
                ax_rg.plot(diam, tab.S, color="tab:purple", lw=1.1, ls="--", label=f"LWP-screened ({int(dq['m'].sum())} h)")
                ax_dv.plot(diam, tab.delta_dex, color="tab:purple", lw=0.8, ls="--")
                dds["LWP-screened"] = dd
        except (OSError, KeyError, ValueError):
            pass
    for ax, title in ((ax_cf, "a  cloud-fraction threshold"), (ax_yr, "b  leave one year out"),
                      (ax_dv, "c  delta(D), all variants"), (ax_rg, "d  regime / LWP screen")):
        ax.set_title(title, loc="left", fontsize=9)
    for ax in (ax_cf, ax_yr, ax_rg):
        ax.plot(diam, tab0.S, color="0.6", lw=2.5, alpha=0.4, zorder=0)
        ax.axhline(0, color="0.6", lw=0.8)
        ax.set_ylabel("S")
        if any(not l.get_label().startswith("_") for l in ax.lines):
            ax.legend(fontsize=6, frameon=False)
        else:
            ax.text(0.5, 0.5, "not available", transform=ax.transAxes, ha="center", color="0.5")
    ax_dv.axhline(0, color="0.6", lw=0.8)
    ax_dv.plot(diam, tab0.delta_dex, color="k", lw=1.5)
    ax_dv.set_ylabel("delta, dex")
    finite = [v for v in dds.values() if np.isfinite(v)]
    if finite:
        ax_dv.text(0.03, 0.95, f"D_Δ across variants: {min(finite):.0f}–{max(finite):.0f} nm",
                   transform=ax_dv.transAxes, fontsize=7, va="top")

    for ax in xaxes:
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(FixedLocator([10, 20, 50, 100, 200, 300, 500]))
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("cutoff diameter, nm", fontsize=8)

    # ---- row 3: what it rests on
    for k, (s, d) in enumerate(loaded):
        c = COLS[k % len(COLS)]
        tt = pd.Series(1, index=pd.DatetimeIndex(d["times"][d["m"]]))
        mon = tt.resample("MS").sum()
        ax_cov.plot(mon.index, mon.values, color=c, lw=0.9, drawstyle="steps-mid")
        y, x100 = d["y_all"][d["m"]], d["ccn_all"][d["m"], i100]
        r = np.log10(y / x100)
        r = r[np.isfinite(r)]
        pct = rows[k]["pct_Nd_gt_Ntot"]
        ax_rat.hist(r, bins=np.arange(-2, 2.05, 0.1), histtype="step", color=c, density=True,
                    label=f"median {10 ** np.median(r):.2f}" + (f", Nd > N_tot {pct:.0f}%" if np.isfinite(pct) else ""))
        if d["dz"] is not None:
            dz = d["dz"][d["m"]]
            dz = dz[np.isfinite(dz)]
            if dz.size >= 20:
                ax_dz.hist(dz[(dz > -1000) & (dz < 3000)], bins=np.arange(-1000, 3050, 100), histtype="step", color=c,
                           weights=np.full(int(((dz > -1000) & (dz < 3000)).sum()), 1 / (dz.size * 100)),
                           label=f"{100 * np.mean(dz <= COUPLED_DZ):.0f}% coupled, {dz.size} h")
    import matplotlib.dates as mdates
    loc = mdates.AutoDateLocator(maxticks=5)
    ax_cov.xaxis.set_major_locator(loc)
    ax_cov.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
    ax_cov.set_title("e  hours per month", loc="left", fontsize=9)
    ax_cov.set_ylabel("hours")
    ax_rat.set_title("f  Nd / N(>100 nm)", loc="left", fontsize=9)
    ax_rat.set_xlabel("log10(Nd / N100)")
    ax_rat.axvline(0, color="0.6", lw=0.8)
    ax_rat.legend(fontsize=6, frameon=False)
    ax_dz.set_title("g  cloud base − surface LCL", loc="left", fontsize=9)
    ax_dz.axvline(COUPLED_DZ, color="0.4", ls=":", lw=0.8)
    ax_dz.set_xlabel("m")
    if ax_dz.patches:
        ax_dz.legend(fontsize=6, frameon=False)
    else:
        ax_dz.text(0.5, 0.5, "no LCL (run cloudnet_lcl.py)", transform=ax_dz.transAxes, ha="center", color="0.5")

    r0 = rows[0]
    ci100 = (ci[i100, 0], ci[i100, 1])
    txt = [f"MAIN: {s0['label']}  [{s0['quality']}]",
           f"{r0['hours']} h on {r0['days']} days, {r0['first']} – {r0['last']}",
           f"screens: cloud_frac ≥ {a.min_cf}; " + "; ".join(d0["notes"]),
           f"S over 50–200 nm: {r0['S_min_50_200']:.2f} – {r0['S_max_50_200']:.2f}",
           f"S(100 nm) {r0['S100']:.2f} [{ci100[0]:.2f}, {ci100[1]:.2f}]",
           f"D_Δ {dd0:.0f} nm [{dd_lo:.0f}, {dd_hi:.0f}]" if np.isfinite(dd0) else "D_Δ: no crossing",
           f"median Nd {r0['Nd_median']:.0f}, N100 {r0['N100_median']:.0f} cm⁻³",
           f"aerosol: N(>D) defined from {_dmin(d0):.0f} nm",
           "", "SOURCES note: " + (comments.get(s0["label"]) or "(none)")]
    for s, d in loaded[1:]:
        txt.append(f"also: {s['label']} [{s['quality']}]" + (f" – {comments[s['label']]}" if comments.get(s["label"]) else ""))
    ax_txt.axis("off")
    ax_txt.text(0, 1, "\n".join(_wrap(x, 44) for x in txt), va="top", fontsize=7, family="monospace",
                transform=ax_txt.transAxes)
    fig.suptitle(f"{site}: susceptibility profile and its basis", fontsize=13, x=0.06, y=0.95, ha="left")
    return fig, rows


def _dmin(d):
    ok = np.isfinite(d["ccn_all"][d["m"]]).mean(axis=0) > 0.5
    return float(d["diam"][ok].min()) if ok.any() else np.nan


def _wrap(s, n):
    import textwrap
    return "\n".join(textwrap.wrap(s, n)) if len(s) > n else s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sites", nargs="*", default=None)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--all-methods", action="store_true", help="also pages for in-situ and ship entries on their own")
    ap.add_argument("--min-cf", type=float, default=0.5)
    ap.add_argument("--n-boot", type=int, default=200)
    ap.add_argument("--out-dir", default="figures/site_review")
    a = ap.parse_args()
    by = sources_by_site(a.sites, a.all_methods)
    if a.list:
        for site, srcs in sorted(by.items()):
            print(site)
            for s in srcs:
                print(f"    {s['label']:28s} {s['method']:12s} {s['quality']:11s} {s['nc']}")
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    os.makedirs(a.out_dir, exist_ok=True)
    os.makedirs("results/site_review", exist_ok=True)
    comments = source_comments()
    all_rows = []
    pdf_path = os.path.join(a.out_dir, "all_sites.pdf" if not a.sites else "selected_sites.pdf")
    with PdfPages(pdf_path) as pdf:
        for site, srcs in sorted(by.items()):
            print(f"{site}: {', '.join(s['label'] for s in srcs)}", flush=True)
            fig, rows = review_site(site, srcs, a, comments)
            if fig is None:
                continue
            png = os.path.join(a.out_dir, re.sub(r"[^A-Za-z0-9-]+", "_", site) + ".png")
            fig.savefig(png, dpi=130, bbox_inches="tight")
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)
            all_rows += rows
            print(f"  -> {png}")
    out = "results/site_review/summary.csv"
    pd.DataFrame(all_rows).to_csv(out, index=False, float_format="%.3f")
    print(f"\nSaved {pdf_path} and {out}")


if __name__ == "__main__":
    main()
