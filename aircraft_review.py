#!/usr/bin/env python
"""One review page per aircraft campaign: the susceptibility profile and what it rests on (companion to site_review.py).

    python aircraft_review.py --list                    # campaigns and the builds that belong to each
    python aircraft_review.py                           # every campaign -> figures/aircraft_review/<campaign>.png + all_campaigns.pdf
    python aircraft_review.py --campaigns ACTIVATE ORACLES --n-boot 100

A campaign is the first word of the SOURCES label (ACTIVATE winter and ACTIVATE summer share a page). Builds in
results/aircraft whose quicklook is not in SOURCES (other probes, separation tests) are added as "unlisted"
variants of their campaign, so a page shows the instrument check too (*_median builds only with --with-median:
the median of sparse 1-Hz probe counts collapses, so the mean is the synthesis choice). The MAIN build is the first by quality, then
most passes. At most 5 builds are drawn; every build is in the summary table.

Each row of an aircraft build is one in-cloud pass (Nd near cloud base) paired with below-cloud aerosol; the CI
resamples whole flights (one flight per day). No cloud-fraction or cloud-base screens apply.

Page layout
  Row 1  S(D) with 95 % flight-block CI (main build) and the other builds; r(D); delta(D) with D_Delta and its CI.
  Row 2  (a) passes <= 100 m vs 100-300 m above the local cloud base; unbinned OLS slope of log Nd on log N(>D) with and
             without log sigma_w as a second predictor (flight-block CI): how much of S is shared with the updraft
         (b) leave one year out (campaigns over >= 2 years), else first vs second half of the flights
         (c) delta(D) for all variants: how far D_Delta moves
         (d) aerosol near the pass (|dt| <= 10 min and <= 20 km) vs farther; low vs high sigma_w; passes with >= 60 s of
             below-cloud aerosol; S from spectra smoothed by a 3-bin running median (noise check)
  Row 3  (e) passes per flight  (f) log10(Nd/N100) with the share of passes where Nd > N_total
         (g) distance between pass and aerosol  (h) summary numbers and the SOURCES note
  Row 4  (i) the below-cloud dN/dlogDp of every pass of the main build, coloured by that pass's Nd, with the median
         (j) the median dN/dlogDp of each build (probe check), interquartile range of the main build shaded
Writes figures/aircraft_review/<campaign>.png, all_campaigns.pdf and results/aircraft_review/summary.csv.
"""
import argparse
import glob
import os
import re
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from arm_ena_nd_pnsd import _base_mask, bootstrap_by_day, cumulative_above, _ci  # noqa: E402
from cloudnet_lcl import built_file  # noqa: E402
from plot_s_at_ddelta import SOURCES, skipped  # noqa: E402
from site_review import COLS, profile, source_comments, _wrap  # noqa: E402

QUAL_ORDER = ["robust", "moderate", "slope only", "Nd unverified", "low", "parked", "unlisted"]
NEAR_DT_S, NEAR_KM = 600.0, 20.0
MIN_PASSES = 20
MIN_AER_S = 60          # s of below-cloud aerosol for the screened variant (one full SMPS scan)
SMOOTH_BINS = 3         # running median over size bins (log D) for the smoothed-spectra variant


def campaign_of(label):
    return label.split(" (")[0].split()[0]


def rank(src):
    """Main builds by quality; among unlisted variants the co-location rebuilds (aircraft_colocate.py) come first."""
    q = QUAL_ORDER.index(src["quality"]) if src["quality"] in QUAL_ORDER else 9
    if src["quality"] == "unlisted" and "coloc" in src["label"]:
        q -= 0.5
    return q


def screens(nc):
    return SimpleNamespace(max_rel_err=None, min_lwp=None, max_cloud_base=None, max_cloud_top=None, max_sza=None,
                           coupled_only=False, dz_coupled=150.0, file=nc, latlon=None)


def load(src):
    with xr.open_dataset(src["nc"]) as ds:
        base, cf, notes = _base_mask(ds, screens(src["nc"]))
        g = lambda v: ds[v].values.astype(float) if v in ds else None   # noqa: E731
        d = dict(diam=ds["diameter"].values, ccn_all=ds["CCN"].values, y_all=ds["CDNC"].values,
                 times=pd.DatetimeIndex(ds.time.values).values, notes=notes, attrs=dict(ds.attrs),
                 ntot=g("N_tot"), above=g("above_base"), aer_dt=g("aer_dt_s"), aer_km=g("aer_dist_km"),
                 sigw=g("sigma_w"), lwc=g("LWC"), n_aer=g("n_aer_s"),
                 psd=ds["dNdlogDp"].values.astype(float) if "dNdlogDp" in ds else None,
                 psd_d=ds["aerosol_diameter"].values.astype(float) if "aerosol_diameter" in ds else None)
    d["m"] = base & np.isfinite(d["y_all"]) & (d["y_all"] > 0)
    return d if d["m"].sum() >= MIN_PASSES else None


def sources_by_campaign(only, with_median=False):
    listed, by, seen = {}, {}, set()
    csvs = sorted(glob.glob("results/**/*_quicklook.csv", recursive=True))
    for csv in csvs:
        p = csv.replace("\\", "/")
        src = next((s for s in SOURCES if re.search(s[0], p)), None)
        if src is None or src[3] != "Aircraft" or src[1] in seen or skipped(p):
            continue
        nc = built_file(p)
        if nc is None:
            continue
        seen.add(src[1])
        listed[p] = True
        by.setdefault(campaign_of(src[1]), []).append(dict(label=src[1], regime=src[2], quality=src[4], nc=nc, csv=p))
    keys = {k.lower(): k for k in by}
    for csv in csvs:                                             # unlisted builds of the same campaigns
        p = csv.replace("\\", "/")
        if "/aircraft/" not in p or p in listed or "_lwpqc" in p:
            continue
        if p.endswith("_median_quicklook.csv") and not with_median:     # aerosol-median builds (sparse 1-Hz probes)
            continue
        stem = os.path.basename(p)[:-len("_quicklook.csv")]
        tok = stem.split("_")[0].lower()
        camp = next((keys[k] for k in keys if k == tok or k.startswith(tok + "-") or k.replace("-", "") == tok), None)
        nc = built_file(p)
        if camp is None or nc is None:
            continue
        var = stem[len(tok):].strip("_").replace("aircraft_", "").replace("aircraft", "") or "default"
        by[camp].append(dict(label=f"{camp} ({var})", regime="", quality="unlisted", nc=nc, csv=p))
    if only:
        want = {x.lower() for x in only}
        by = {k: v for k, v in by.items() if k.lower() in want}
    return by


def review_campaign(camp, srcs, a, comments):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, NullFormatter, ScalarFormatter

    loaded = []
    for s in srcs:
        try:
            d = load(s)
        except (OSError, KeyError, ValueError) as e:
            print(f"  {s['label']}: cannot read {s['nc']} ({e})")
            continue
        if d is None:
            print(f"  {s['label']}: fewer than {MIN_PASSES} passes")
            continue
        loaded.append((s, d))
    if not loaded:
        return None, []
    loaded.sort(key=lambda sd: (rank(sd[0]), -sd[1]["m"].sum()))
    s0, d0 = loaded[0]
    m0, diam = d0["m"], d0["diam"]
    t0 = pd.DatetimeIndex(d0["times"])
    i100 = int(np.argmin(np.abs(diam - 100)))
    tab0, dd0 = profile(d0, m0)
    sb, db = bootstrap_by_day(d0["times"][m0], d0["ccn_all"][m0], d0["y_all"][m0], diam, a.n_boot)
    ci = np.array([_ci(sb[:, i]) for i in range(len(diam))])
    dd_lo, dd_hi = _ci(db)

    fig = plt.figure(figsize=(14, 14))
    gs = fig.add_gridspec(4, 4, height_ratios=[1.15, 1, 1, 1.1], hspace=0.45, wspace=0.32)
    ax_s, ax_r, ax_d = fig.add_subplot(gs[0, 0:2]), fig.add_subplot(gs[0, 2]), fig.add_subplot(gs[0, 3])
    ax_ab, ax_yr, ax_dv, ax_ae = (fig.add_subplot(gs[1, i]) for i in range(4))
    ax_fl, ax_rat, ax_km, ax_txt = (fig.add_subplot(gs[2, i]) for i in range(4))
    ax_psd, ax_psdb = fig.add_subplot(gs[3, 0:2]), fig.add_subplot(gs[3, 2:4])
    xaxes = [ax_s, ax_r, ax_d, ax_ab, ax_yr, ax_dv, ax_ae]

    # ---- row 1
    ax_s.fill_between(diam, ci[:, 0], ci[:, 1], color="0.85", lw=0, label="95% flight-block CI")
    rows = []
    for k, (s, d) in enumerate(loaded):
        tab, dd = (tab0, dd0) if k == 0 else profile(d, d["m"])
        y, x100 = d["y_all"][d["m"]], d["ccn_all"][d["m"], i100]
        ntot = d["ntot"][d["m"]] if d["ntot"] is not None else None
        tt = pd.DatetimeIndex(d["times"][d["m"]])
        sel50 = (diam >= 50) & (diam <= 200)
        rows.append(dict(campaign=camp, label=s["label"], quality=s["quality"], main=k == 0, passes=int(d["m"].sum()),
                         flights=tt.normalize().nunique(), first=f"{tt.min():%Y-%m}", last=f"{tt.max():%Y-%m}",
                         S100=tab.S[i100], S_min_50_200=np.nanmin(tab.S[sel50]) if np.isfinite(tab.S[sel50]).any() else np.nan,
                         S_max_50_200=np.nanmax(tab.S[sel50]) if np.isfinite(tab.S[sel50]).any() else np.nan,
                         D_Delta=dd, Nd_median=np.nanmedian(y), N100_median=np.nanmedian(x100),
                         Nd_over_N100_median=np.nanmedian(y / x100),
                         pct_Nd_gt_Ntot=100 * np.nanmean(y > ntot) if ntot is not None else np.nan,
                         aer_min_nm=float(diam[np.isfinite(d["ccn_all"][d["m"]]).any(axis=0)].min()), file=s["nc"]))
        if k >= len(COLS):
            continue
        kw = dict(color=COLS[k], lw=2.0 if k == 0 else 1.1, ls="-" if k == 0 else "--",
                  label=f"{s['label']} [{s['quality']}], {int(d['m'].sum())} passes")
        ax_s.plot(diam, tab.S, **kw)
        ax_r.plot(diam, tab.r, **kw)
        ax_d.plot(diam, tab.delta_dex, **kw)
    ax_s.axhline(0, color="0.6", lw=0.8)
    ax_s.set_ylabel("susceptibility S")
    ax_s.set_title("S(D), main build with 95% CI", loc="left", fontsize=9)
    ax_s.legend(fontsize=6.5, frameon=False, loc="best")
    ax_r.set_title("r(D)", loc="left", fontsize=9)
    ax_r.set_ylabel("Pearson r (bin medians)")
    ax_d.set_title("closure offset; D_Δ dotted", loc="left", fontsize=9)
    ax_d.axhline(0, color="0.6", lw=0.8)
    ax_d.set_ylabel("mean log Nd − mean log N(>D), dex")
    if np.isfinite(dd0):
        for ax in (ax_s, ax_r, ax_d):
            ax.axvline(dd0, color="tab:blue", lw=0.8, ls=":")
        if np.isfinite(dd_lo):
            ax_d.axvspan(dd_lo, dd_hi, color="tab:blue", alpha=0.12, lw=0)

    # ---- row 2
    variants = []
    if d0["above"] is not None:
        for lab, sel, c in (("≤ 100 m above base", d0["above"] <= 100, "tab:green"),
                            ("100–300 m above base", d0["above"] > 100, "tab:red")):
            mk = m0 & sel
            if mk.sum() >= MIN_PASSES:
                variants.append((ax_ab, f"{lab} ({mk.sum()})", mk, c))
    years = pd.Series(t0[m0].year).value_counts()
    if len(years) > 1:
        ycols = plt.cm.viridis(np.linspace(0, 0.95, len(years)))
        for yr, c in zip(sorted(years.index), ycols):
            mk = m0 & (t0.year != yr)
            if mk.sum() >= MIN_PASSES:
                variants.append((ax_yr, f"without {yr} ({mk.sum()} left)", mk, c))
        yr_title = "b  leave one year out"
    else:
        fl = np.array(sorted(set(t0[m0].normalize())))
        half = t0.normalize().isin(fl[: len(fl) // 2])
        for lab, sel, c in (("first half of flights", half, "tab:blue"), ("second half of flights", ~half, "tab:orange")):
            mk = m0 & sel
            if mk.sum() >= MIN_PASSES:
                variants.append((ax_yr, f"{lab} ({mk.sum()})", mk, c))
        yr_title = "b  first vs second half of flights"
    if d0["aer_dt"] is not None and d0["aer_km"] is not None:
        near = (np.abs(d0["aer_dt"]) <= NEAR_DT_S) & (d0["aer_km"] <= NEAR_KM)
        for lab, sel, c in ((f"aerosol ≤ {NEAR_DT_S / 60:.0f} min, ≤ {NEAR_KM:.0f} km", near, "tab:purple"),
                            ("aerosol farther", ~near, "tab:brown")):
            mk = m0 & sel
            if mk.sum() >= MIN_PASSES:
                variants.append((ax_ae, f"{lab} ({mk.sum()})", mk, c))
    if d0["sigw"] is not None and np.isfinite(d0["sigw"][m0]).sum() >= 2 * MIN_PASSES:
        med = np.nanmedian(d0["sigw"][m0])
        for lab, sel, c in ((f"σ_w ≤ {med:.2f} m/s", d0["sigw"] <= med, "tab:olive"), (f"σ_w > {med:.2f} m/s", d0["sigw"] > med, "tab:gray")):
            mk = m0 & sel
            if mk.sum() >= MIN_PASSES:
                variants.append((ax_ae, f"{lab} ({mk.sum()})", mk, c))
    if d0["n_aer"] is not None:
        mk = m0 & (d0["n_aer"] >= MIN_AER_S)
        if mk.sum() >= MIN_PASSES and mk.sum() < m0.sum():
            variants.append((ax_ae, f"aerosol ≥ {MIN_AER_S:.0f} s ({mk.sum()})", mk, "tab:cyan"))
    dds = {}
    for ax, lab, mk, c in variants:
        tab, dd = profile(d0, mk)
        ax.plot(diam, tab.S, color=c, lw=1.1, label=lab)
        ax_dv.plot(diam, tab.delta_dex, color=c, lw=0.8, alpha=0.8)
        dds[lab] = dd
    extra = {}
    sm = smoothed_variant(d0, m0, diam)
    if sm is not None:
        tab_s, dd_s, note_s = sm
        ax_ae.plot(diam, tab_s.S, color="k", lw=1.1, ls="--", label=f"smoothed spectra ({SMOOTH_BINS}-bin median)")
        ax_dv.plot(diam, tab_s.delta_dex, color="k", lw=0.8, ls="--")
        dds["smoothed spectra"] = dd_s
        extra["S100_smoothed"] = tab_s.S[i100]
        print(f"  smoothed-spectra check: {note_s}")
    if d0["n_aer"] is not None:
        mk = m0 & (d0["n_aer"] >= MIN_AER_S)
        extra["passes_aer60"] = int(mk.sum())
        extra["S100_aer60"] = profile(d0, mk)[0].S[i100] if mk.sum() >= MIN_PASSES else np.nan
    pr = partial_sigma_w(d0, m0, diam, a.n_boot)
    if pr is not None:
        s_ols, s_par, lo, hi, n_par = pr
        ax_ab.fill_between(diam, lo, hi, color="tab:blue", alpha=0.12, lw=0)
        ax_ab.plot(diam, s_ols, color="tab:gray", lw=1.1, ls="--", label=f"unbinned OLS ({n_par})")
        ax_ab.plot(diam, s_par, color="tab:blue", lw=1.4, label=f"OLS | log σ_w, 95% CI ({n_par})")
        extra["S100_ols"], extra["S100_ols_given_sigw"] = s_ols[i100], s_par[i100]
    rows[0].update(extra)
    for ax, title in ((ax_ab, "a  height above base; slope given σ_w"), (ax_yr, yr_title), (ax_dv, "c  delta(D), all variants"),
                      (ax_ae, "d  aerosol pairing / turbulence / spectra")):
        ax.set_title(title, loc="left", fontsize=9)
    for ax in (ax_ab, ax_yr, ax_ae):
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

    # ---- row 3
    per = pd.Series(1, index=t0[m0].normalize()).groupby(level=0).sum()
    ax_fl.bar(range(len(per)), per.values, color="0.4", width=0.8)
    ax_fl.set_title(f"e  passes per flight ({len(per)} flights)", loc="left", fontsize=9)
    ax_fl.set_xlabel("flight (chronological)")
    ax_fl.set_ylabel("passes")
    for k, (s, d) in enumerate(loaded[:len(COLS)]):
        c = COLS[k]
        y, x100 = d["y_all"][d["m"]], d["ccn_all"][d["m"], i100]
        r = np.log10(y / x100)
        r = r[np.isfinite(r)]
        pct = rows[k]["pct_Nd_gt_Ntot"]
        if r.size:
            ax_rat.hist(r, bins=np.arange(-2, 2.05, 0.1), histtype="step", color=c, density=True,
                        label=f"median {10 ** np.median(r):.2f}" + (f", Nd > N_tot {pct:.0f}%" if np.isfinite(pct) else ""))
        if d["aer_km"] is not None:
            km = d["aer_km"][d["m"]]
            km = km[np.isfinite(km)]
            if km.size:
                dt = np.abs(d["aer_dt"][d["m"]]) / 60 if d["aer_dt"] is not None else np.array([np.nan])
                ax_km.hist(km, bins=np.arange(0, 52, 2), histtype="step", color=c, density=True,
                           label=f"median {np.median(km):.0f} km, {np.nanmedian(dt):.0f} min")
    ax_rat.set_title("f  Nd / N(>100 nm)", loc="left", fontsize=9)
    ax_rat.set_xlabel("log10(Nd / N100)")
    ax_rat.axvline(0, color="0.6", lw=0.8)
    ax_rat.legend(fontsize=6, frameon=False)
    ax_km.set_title("g  pass–aerosol distance", loc="left", fontsize=9)
    ax_km.set_xlabel("km")
    if ax_km.patches:
        ax_km.legend(fontsize=6, frameon=False)
    else:
        ax_km.text(0.5, 0.5, "not in the build", transform=ax_km.transAxes, ha="center", color="0.5")

    # ---- row 4: the aerosol behind each pass
    psd_panels(ax_psd, ax_psdb, loaded, dd0, plt, fig)

    r0 = rows[0]
    txt = [f"MAIN: {s0['label']}  [{s0['quality']}]",
           f"{r0['passes']} passes on {r0['flights']} flights, {r0['first']} – {r0['last']}",
           f"S over 50–200 nm: {r0['S_min_50_200']:.2f} – {r0['S_max_50_200']:.2f}",
           f"S(100 nm) {r0['S100']:.2f} [{ci[i100, 0]:.2f}, {ci[i100, 1]:.2f}]",
           f"D_Δ {dd0:.0f} nm [{dd_lo:.0f}, {dd_hi:.0f}]" if np.isfinite(dd0) else "D_Δ: no crossing",
           f"median Nd {r0['Nd_median']:.0f}, N100 {r0['N100_median']:.0f} cm⁻³",
           f"aerosol: N(>D) defined from {r0['aer_min_nm']:.0f} nm",
           "", "SOURCES note: " + (comments.get(s0["label"]) or "(none)")]
    for s, d in loaded[1:]:
        txt.append(f"also: {s['label']} [{s['quality']}]" + (f" – {comments[s['label']]}" if comments.get(s["label"]) else ""))
    ax_txt.axis("off")
    ax_txt.text(0, 1, "\n".join(_wrap(x, 44) for x in txt), va="top", fontsize=6.5, family="monospace",
                transform=ax_txt.transAxes)
    fig.suptitle(f"{camp}: susceptibility profile and its basis (aircraft)", fontsize=13, x=0.06, y=0.95, ha="left")
    return fig, rows


def smooth_psd(P, n=SMOOTH_BINS):
    """Running median over n neighbouring size bins (log D order) of each pass's dN/dlogDp."""
    return pd.DataFrame(P).T.rolling(n, center=True, min_periods=2).median().T.to_numpy()


def smoothed_variant(d, m, diam):
    """S(D) with N(>D) recomputed from smoothed spectra; None if the build has no spectra."""
    if d["psd"] is None or d["psd_d"] is None:
        return None
    P, D = d["psd"][m], d["psd_d"]
    o = np.argsort(D)
    P, D = P[:, o], D[o]
    raw = cumulative_above(P, D, diam)
    smo = cumulative_above(smooth_psd(P), D, diam)
    ref = d["ccn_all"][m]
    with np.errstate(invalid="ignore", divide="ignore"):
        k = np.isfinite(raw) & np.isfinite(ref) & (ref > 0)
        agree = np.nanmedian(raw[k] / ref[k]) if k.any() else np.nan
    cc = np.full(d["ccn_all"].shape, np.nan)
    cc[m] = smo
    tab, d_delta = profile(dict(d, ccn_all=cc), m)
    return tab, d_delta, f"N(>D) from the stored spectra / build CCN, median {agree:.3f} (1 = same spectra)"


def partial_sigma_w(d, m, diam, n_boot, seed=3):
    """Unbinned OLS slope of log Nd on log N(>D), and the same with log sigma_w as a second predictor,
    with a flight-block bootstrap CI on the partial slope. None without sigma_w."""
    if d["sigw"] is None:
        return None
    k = m & np.isfinite(d["sigw"]) & (d["sigw"] > 0)
    if k.sum() < 2 * MIN_PASSES:
        return None
    ly, lw = np.log10(d["y_all"][k]), np.log10(d["sigw"][k])
    lx = np.log10(np.where(d["ccn_all"][k] > 0, d["ccn_all"][k], np.nan))
    days = pd.DatetimeIndex(d["times"][k]).normalize()
    ud = np.array(sorted(set(days)))
    idx = {u: np.flatnonzero(days == u) for u in ud}

    def fit(rows):
        s1, s2 = np.full(len(diam), np.nan), np.full(len(diam), np.nan)
        for j in range(len(diam)):
            x = lx[rows, j]
            g = np.isfinite(x)
            if g.sum() < 10:
                continue
            X1 = np.c_[np.ones(g.sum()), x[g]]
            X2 = np.c_[X1, lw[rows][g]]
            s1[j] = np.linalg.lstsq(X1, ly[rows][g], rcond=None)[0][1]
            s2[j] = np.linalg.lstsq(X2, ly[rows][g], rcond=None)[0][1]
        return s1, s2

    all_rows = np.arange(k.sum())
    s_ols, s_par = fit(all_rows)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        pick = rng.choice(ud, size=len(ud), replace=True)
        boots.append(fit(np.concatenate([idx[u] for u in pick]))[1])
    lo, hi = np.nanpercentile(np.array(boots), [2.5, 97.5], axis=0)
    return s_ols, s_par, lo, hi, int(k.sum())


def psd_panels(ax, axb, loaded, dd0, plt, fig):
    """(i) every pass's below-cloud dN/dlogDp coloured by its Nd; (j) median spectrum per build."""
    from matplotlib.colors import LogNorm
    s0, d0 = loaded[0]
    if d0["psd"] is None or d0["psd_d"] is None:
        for a_ in (ax, axb):
            a_.text(0.5, 0.5, "no dNdlogDp in the build", transform=a_.transAxes, ha="center", color="0.5")
        return
    o = np.argsort(d0["psd_d"])
    D, nd = d0["psd_d"][o], d0["y_all"][d0["m"]]
    P = smooth_psd(d0["psd"][d0["m"]][:, o])
    keep = D >= 10.0                                     # cutoffs start at 10 nm
    P, D = P[:, keep], D[keep]
    ok = np.isfinite(P).any(axis=1) & (nd > 0)
    P, nd = P[ok], nd[ok]
    norm = LogNorm(vmin=max(np.nanpercentile(nd, 2), 1), vmax=np.nanpercentile(nd, 98))
    cmap = plt.cm.viridis
    order = np.argsort(nd)
    for i in order:
        ax.plot(D, np.where(P[i] > 0, P[i], np.nan), color=cmap(norm(nd[i])), lw=0.5, alpha=0.35)
    med = np.nanmedian(np.where(P > 0, P, np.nan), axis=0)
    ax.plot(D, med, color="k", lw=2, label=f"median of {len(P)} passes")
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cax = ax.inset_axes([0.62, 0.9, 0.34, 0.035])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_label("pass Nd, cm⁻³", fontsize=7, labelpad=1)
    cb.ax.tick_params(labelsize=6)
    from matplotlib.ticker import FixedLocator as _FL, NullFormatter as _NF, ScalarFormatter as _SF
    tk = [v for v in (5, 10, 20, 50, 100, 200, 500, 1000, 2000) if norm.vmin <= v <= norm.vmax]
    if len(tk) < 2:                                      # narrow Nd range: label the ends and the middle
        tk = sorted({round(v, -1) or round(v) for v in np.geomspace(norm.vmin, norm.vmax, 3)})
    cb.ax.xaxis.set_major_locator(_FL(tk))
    cb.ax.xaxis.set_major_formatter(_SF())
    cb.ax.xaxis.set_minor_formatter(_NF())
    ax.set_title(f"i  each pass's below-cloud dN/dlogDp, {s0['label']} (colour = Nd; {SMOOTH_BINS}-bin median)",
                 loc="left", fontsize=9)
    for k, (s, d) in enumerate(loaded[:len(COLS)]):
        if d["psd"] is None or d["psd_d"] is None:
            continue
        oo = np.argsort(d["psd_d"])
        Dq = d["psd_d"][oo]
        Q = smooth_psd(d["psd"][d["m"]][:, oo])
        Q, Dq = Q[:, Dq >= 10.0], Dq[Dq >= 10.0]
        Q = np.where(Q > 0, Q, np.nan)
        if not np.isfinite(Q).any():
            continue
        axb.plot(Dq, np.nanmedian(Q, axis=0), color=COLS[k], lw=2.0 if k == 0 else 1.1,
                 ls="-" if k == 0 else "--", label=f"{s['label']} ({int(d['m'].sum())})")
        if k == 0:
            axb.fill_between(Dq, np.nanpercentile(Q, 25, axis=0), np.nanpercentile(Q, 75, axis=0),
                             color="0.85", lw=0, label="main build, interquartile range")
    axb.set_title("j  median below-cloud dN/dlogDp per build", loc="left", fontsize=9)
    from matplotlib.ticker import FixedLocator, NullFormatter, ScalarFormatter
    for a_ in (ax, axb):
        a_.set_xscale("log")
        a_.set_yscale("log")
        a_.xaxis.set_major_locator(FixedLocator([10, 20, 50, 100, 200, 500, 1000, 2000]))
        a_.xaxis.set_major_formatter(ScalarFormatter())
        a_.xaxis.set_minor_formatter(NullFormatter())
        a_.set_xlabel("aerosol diameter, nm")
        a_.set_ylabel("dN/dlogDp, cm⁻³")
        lo, hi = np.nanpercentile(np.where(P > 0, P, np.nan), [1, 99.5])
        a_.set_ylim(max(lo, 1e-2), hi * 2)
        if np.isfinite(dd0):
            a_.axvline(dd0, color="tab:blue", lw=0.9, ls=":", label=f"D_Δ {dd0:.0f} nm")
        a_.legend(fontsize=6.5, frameon=False, loc="lower left")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--campaigns", nargs="*", default=None)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--with-median", action="store_true", help="also the *_median builds (median below-cloud aerosol)")
    ap.add_argument("--n-boot", type=int, default=200)
    ap.add_argument("--out-dir", default="figures/aircraft_review")
    a = ap.parse_args()
    by = sources_by_campaign(a.campaigns, a.with_median)
    if a.list:
        for camp, srcs in sorted(by.items()):
            print(camp)
            for s in srcs:
                print(f"    {s['label']:40s} {s['quality']:10s} {s['nc']}")
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    os.makedirs(a.out_dir, exist_ok=True)
    os.makedirs("results/aircraft_review", exist_ok=True)
    comments = source_comments()
    all_rows = []
    pdf_path = os.path.join(a.out_dir, "all_campaigns.pdf" if not a.campaigns else "selected_campaigns.pdf")
    with PdfPages(pdf_path) as pdf:
        for camp, srcs in sorted(by.items()):
            print(f"{camp}: {', '.join(s['label'] for s in srcs)}", flush=True)
            fig, rows = review_campaign(camp, srcs, a, comments)
            if fig is None:
                continue
            png = os.path.join(a.out_dir, re.sub(r"[^A-Za-z0-9-]+", "_", camp) + ".png")
            fig.savefig(png, dpi=130, bbox_inches="tight")
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)
            all_rows += rows
            print(f"  -> {png}")
    out = "results/aircraft_review/summary.csv"
    pd.DataFrame(all_rows).to_csv(out, index=False, float_format="%.3f")
    print(f"\nSaved {pdf_path} and {out}")


if __name__ == "__main__":
    main()
