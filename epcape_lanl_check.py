#!/usr/bin/env python
"""EPCAPE Mt. Soledad: what the LANL GCVI data (EPCAPE-PT-LANL, doi:10.5439/2382703, 20 Oct - 4 Dec 2023)
add to the CVI and clear-air pairings.

Part 1  CVI enhancement factor (EF) / residual closure
    LANL state EF = 6.7 (100 lpm of cloud air into 15 lpm of CVI sample flow) and say it must still be applied.
    Each droplet above the CVI cut (~9 um, FM-120 "CVI Cutoff Sum") should leave one residual, so in cloud
        empirical EF  = residual number (raw, behind the CVI) / FM-120 droplets above the cut
        closure       = residual number / EF / droplets above the cut   (~1-1.5 is good, cf. ACE-ENA 1.55)
    From (a) the 10-min SMPS scans fully on the CVI (15-667 nm) and (b) the 10-s CPC on the CVI, averaged to the
    5-min FM-120 samples (far more data). Split by month/day, droplet effective diameter and LWC to see whether
    the ratio drifts (flows/EF) or depends on the droplets (cut efficiency). For comparison: the Petters SMPS
    (Mar-Jul 2023) gives residual / droplets above the cut = 10.4 (IQR 6.7-15).

Part 2  Clear-air pairing with the LANL SMPS (second sizer for epcape_build.py, which uses the SEMS)
    Hourly FM-120 Nd in cloud paired with LANL SMPS scans taken with the CVI off in clear air within +/- window,
    written in the epcape_build.py layout (CDNC, CCN(time, radius), cloud_frac, ...) so
    `arm_ena_nd_pnsd.py quicklook` runs on it. With --sems-dir, LANL SMPS and SEMS clear-air N(>D) are also
    compared scan by scan (same 10 min) as an instrument check.

    python epcape_lanl_check.py --lanl-dir data/epcape_lanl \
        --fm data/epcape_soledad/epcape_fm120_5min_compact.csv \
        --sems-dir data/epcape_soledad/sems --logs-dir data/epcape_soledad/sems_logs \
        --out results/epcape/epcape_soledad_lanl_smps_hourly.nc
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from arm_ena_nd_pnsd import RADII_NM, cumulative_above   # noqa: E402
from epcape_build import read_fm, read_sems_ccn, read_sems_logs   # noqa: E402

FLAG = "CVI_Flag[bool]"


def _one(lanl_dir, pattern):
    f = sorted(glob.glob(os.path.join(lanl_dir, pattern)))
    if not f:
        sys.exit(f"No {pattern} in {lanl_dir}")
    return f[0]


def read_lanl_sizer(lanl_dir, inst="SMPS"):
    """10-min LANL sizer file -> (DataFrame of dN/dlogDp bins, diameters nm, CVI flag Series). Time = interval start."""
    d = pd.read_csv(_one(lanl_dir, f"*10min_{inst}*.csv"))
    t = pd.to_datetime(d["Epoch_UTC"], unit="s")
    bins = [c for c in d.columns if _isnum(c)]
    dp = np.array([float(c) for c in bins])
    arr = np.array(d[bins].apply(pd.to_numeric, errors="coerce").to_numpy(float), copy=True)
    arr[arr < 0] = np.nan
    flag = pd.Series(pd.to_numeric(d[FLAG], errors="coerce").to_numpy(), index=t)
    data = np.isfinite(arr).any(axis=1)
    # bins empty in many scans (the top bins after the post-maintenance re-binning) make N(>D) NaN in
    # cumulative_above: keep bins present in >= 90% of the scans that have data, then whole scans only
    frac = np.isfinite(arr[data]).mean(axis=0)
    kb = frac >= 0.9
    arr, dp = arr[:, kb], dp[kb]
    ok = data & np.isfinite(arr).all(axis=1) & (np.nansum(arr, axis=1) > 0)
    print(f"LANL {inst}: {data.sum()} scans with data; kept {kb.sum()} of {len(kb)} bins ({dp[0]:.0f}-{dp[-1]:.0f} nm); "
          f"{ok.sum()} complete scans")
    return pd.DataFrame(arr[ok], index=t[ok], columns=dp), dp, flag[ok]


def read_lanl_cpc(lanl_dir):
    d = pd.read_csv(_one(lanl_dir, "*10sec_CPC*.csv"))
    t = pd.to_datetime(d["Epoch_UTC"], unit="s")
    nc = [c for c in d.columns if c.startswith("NumberConcentration") and c.endswith("_QC")] or \
         [c for c in d.columns if c.startswith("NumberConcentration")]
    qc = [c for c in d.columns if "ontrol_Flag" in c]                 # the file spells it "QaulityControl_Flag"
    n = pd.to_numeric(d[nc[0]], errors="coerce")
    good = (pd.to_numeric(d[qc[0]], errors="coerce") == 0) if qc else pd.Series(True, index=d.index)
    out = pd.DataFrame({"N": n.where(good & (n >= 0)).to_numpy(),
                        "flag": pd.to_numeric(d[FLAG], errors="coerce").to_numpy()}, index=t)
    return out[~out.index.duplicated()].sort_index()


def _isnum(c):
    try:
        float(c)
        return True
    except ValueError:
        return False


def _total(arr, dp):
    """Integrated number over the measured range from dN/dlogDp (edges = geometric midpoints)."""
    e = np.sqrt(dp[1:] * dp[:-1])
    e = np.r_[dp[0] ** 2 / e[0], e, dp[-1] ** 2 / e[-1]]
    return np.nansum(arr * np.diff(np.log10(e)), axis=1)


def q(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return "n=0"
    return f"n={len(x):5d}  median {np.median(x):6.2f}  IQR {np.quantile(x, .25):6.2f}-{np.quantile(x, .75):6.2f}"


def part1(a, fm, smps, dp, sflag, cpc):
    print("\n===== Part 1: CVI enhancement factor and residual closure =====")
    cloud = fm[(fm.LWC >= a.lwc_cloud) & (fm.N9 > a.min_n9)]
    # (a) SMPS: 10-min scans fully on the CVI; FM-120 mean over the two 5-min samples of the interval
    on = smps[sflag >= 0.99]
    rows = []
    for t, spec in on.iterrows():
        w = fm.loc[t:t + pd.Timedelta("9min")]
        if len(w) < 2 or (w.LWC < a.lwc_cloud).any() or (w.N9 <= a.min_n9).any():
            continue
        rows.append((t, _total(spec.to_numpy()[None, :], dp)[0],
                     cumulative_above(spec.to_numpy()[None, :], dp, np.array([100.0]))[0, 0],
                     w.N9.mean(), w.Nd.mean(), w.ED.mean(), w.LWC.mean()))
    S = pd.DataFrame(rows, columns=["t", "Nres", "Nres100", "N9", "Nd", "ED", "LWC"]).set_index("t")
    print(f"(a) SMPS 10-min scans fully on the CVI: {len(on)}; in cloud with FM-120 both 5-min samples: {len(S)}")
    if len(S):
        print(f"    empirical EF   = N_res(15-667 nm) / N9     {q(S.Nres / S.N9)}")
        print(f"    closure (EF={a.ef:g}) = N_res / EF / N9        {q(S.Nres / a.ef / S.N9)}")
        print(f"    N_res / EF / Nd (all droplets)            {q(S.Nres / a.ef / S.Nd)}")
        print(f"    share of residuals > 100 nm               {q(S.Nres100 / S.Nres)}")
        print(f"    FM-120 in these scans: N9/Nd {q(S.N9 / S.Nd)}; ED {q(S.ED)} um")
    # (b) CPC 10 s on the CVI -> 5-min samples matching the FM-120 timestamps (interval start)
    c = cpc.copy()
    c["t5"] = c.index.floor("5min")
    g = c.groupby("t5").agg(N=("N", "median"), fon=("flag", "mean"), n=("N", "count"))
    g = g[(g.fon >= 0.95) & (g.n >= 10)]          # the CPC has no data for ~2/3 of the CVI time; >= 10 of 30 rows
    C = g.join(cloud[["N9", "Nd", "ED", "LWC"]], how="inner").dropna()
    w = g.join(fm[["LWC", "N9"]], how="left")
    print(f"\n(b) CPC 5-min samples on the CVI (>= 95% of rows, >= 10 valid): {len(g)}; FM-120 LWC there: "
          f">= {a.lwc_cloud}: {(w.LWC >= a.lwc_cloud).sum()}, 0.01-{a.lwc_cloud}: {((w.LWC >= 0.01) & (w.LWC < a.lwc_cloud)).sum()}, "
          f"< 0.01: {(w.LWC < 0.01).sum()}, missing: {w.LWC.isna().sum()}; in cloud with N9 > {a.min_n9}: {len(C)}")
    if len(C):
        C["EF_emp"] = C.N / C.N9
        print(f"    empirical EF   = CPC_CVI / N9              {q(C.EF_emp)}")
        print(f"    closure (EF={a.ef:g}) = CPC_CVI / EF / N9      {q(C.N / a.ef / C.N9)}")
        print(f"    r(log CPC_CVI, log N9) = {np.corrcoef(np.log(C.N.clip(lower=1e-3)), np.log(C.N9))[0, 1]:.2f}"
              f";  r(log CPC_CVI, log Nd) = {np.corrcoef(np.log(C.N.clip(lower=1e-3)), np.log(C.Nd))[0, 1]:.2f}")
        print("    empirical EF by day:")
        for d, x in C.groupby(C.index.date).EF_emp:
            if len(x) >= 6:
                print(f"      {d}  {q(x)}")
        for col, lab in (("ED", "droplet ED (um)"), ("LWC", "LWC (g m-3)"), ("N9", "N9 (cm-3)")):
            tq = pd.qcut(C[col], 3, duplicates="drop")
            print(f"    empirical EF by {lab} tercile:")
            for k, x in C.groupby(tq, observed=True).EF_emp:
                print(f"      {str(k):>22s}  {q(x)}")
        if len(S):
            j = S.join(C.EF_emp.rename("cpc_ef"), how="inner")
            if len(j):
                print(f"    same 10-min intervals: SMPS/N9 vs CPC/N9 -> ratio {q(j.Nres / j.N9 / j.cpc_ef)}")


def part2(a, fm, smps, dp, sflag):
    print("\n===== Part 2: clear-air pairing with the LANL SMPS =====")
    cut = 2.0 * RADII_NM
    off = smps[sflag <= 0.01]
    lwc = fm.LWC.reindex(off.index, method="nearest", tolerance=pd.Timedelta("5min"))
    off = off[(lwc < a.lwc_clear).fillna(False).to_numpy()]
    ccn = pd.DataFrame(cumulative_above(off.to_numpy(), dp, cut), index=off.index)
    band = cumulative_above(off.to_numpy(), dp, np.array([20.0, 70.0, 100.0, 500.0]))
    aux = pd.DataFrame({"ait": band[:, 0] - band[:, 2], "n70": band[:, 1] - band[:, 3]}, index=off.index)
    print(f"LANL SMPS clear-air scans with the CVI off: {len(off)} ({off.index.min()} - {off.index.max()})")

    incloud = fm.LWC >= a.lwc_cloud
    hourly = fm[incloud].resample("1h").mean()
    hourly["cloud_frac"] = (fm.LWC.resample("1h").apply(lambda s: (s >= a.lwc_cloud).sum() / 12.0)).reindex(hourly.index)
    hourly = hourly[(hourly.cloud_frac >= a.min_cloud_frac)]
    win = pd.Timedelta(hours=a.window_h)
    hourly = hourly[(hourly.index >= off.index.min() - win) & (hourly.index <= off.index.max() + win)]
    st = ccn.index.values
    rows, rows_pre, ax = [], [], []
    for h in hourly.index:
        mid = h + pd.Timedelta("30min")
        i0, i1 = np.searchsorted(st, (mid - win).to_datetime64()), np.searchsorted(st, (mid + win).to_datetime64())
        sel, sa = ccn.iloc[i0:i1], aux.iloc[i0:i1]
        pre = sel[sel.index < h]
        rows.append(sel.mean().to_numpy() if len(sel) >= a.min_scans else np.full(len(cut), np.nan))
        rows_pre.append(pre.mean().to_numpy() if len(pre) >= a.min_scans // 2 else np.full(len(cut), np.nan))
        ax.append([sa.ait.mean(), sa.n70.mean(), len(sel),
                   float(np.mean(np.abs((sel.index - mid).total_seconds()))) / 3600 if len(sel) else np.nan])
    C, Cp, ax = np.array(rows), np.array(rows_pre), np.array(ax)
    ok = np.isfinite(C).any(axis=1) & np.isfinite(hourly.Nd.to_numpy())
    hh = hourly[ok]
    print(f"Cloudy hours in the LANL window (cloud_frac >= {a.min_cloud_frac}): {len(hourly)}; matched: {ok.sum()} "
          f"(cloud_frac >= 0.8: {(hh.cloud_frac >= 0.8).sum()})")
    if ok.sum():
        ds = xr.Dataset(
            {"CDNC": ("time", hh.Nd.to_numpy(), {"units": "cm-3", "long_name": "FM-120 Nd, hourly mean of in-cloud 5-min samples"}),
             "CCN": (("time", "radius"), C[ok], {"units": "cm-3", "long_name": f"N(D > 2*radius), LANL SMPS clear-air CVI-off scans within +/-{a.window_h:g} h"}),
             "CCN_pre": (("time", "radius"), Cp[ok], {"units": "cm-3"}),
             "cloud_frac": ("time", hh.cloud_frac.to_numpy(), {"units": "1"}),
             "LWC": ("time", hh.LWC.to_numpy(), {"units": "g m-3"}),
             "ED": ("time", hh.ED.to_numpy(), {"units": "um"}),
             "N_droplets_gt9um": ("time", hh.N9.to_numpy(), {"units": "cm-3"}),
             "N_aitken_20_100": ("time", ax[ok, 0], {"units": "cm-3"}),
             "N70_500": ("time", ax[ok, 1], {"units": "cm-3"}),
             "n_clear_scans": ("time", ax[ok, 2]),
             "mean_scan_offset_h": ("time", ax[ok, 3], {"units": "h"})},
            coords={"time": hh.index.values, "radius": ("radius", RADII_NM, {"units": "nm"}),
                    "diameter": ("radius", cut, {"units": "nm"})},
            attrs={"site": "EPCAPE Mt. Soledad (La Jolla, 250 m), LANL SMPS",
                   "nd_source": "FM-120, doi:10.6075/J0NG4RMV",
                   "aerosol_source": "LANL SMPS (EPCAPE-PT-LANL, doi:10.5439/2382703), CVI off, clear air, 1 um cyclone inlet",
                   "lwc_cloud": a.lwc_cloud, "lwc_clear": a.lwc_clear, "window_h": a.window_h,
                   "note": "Data: consult the PIs (Gorkowski, LANL; Robinson/Chang/Russell for FM-120) before publication."})
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        ds.to_netcdf(a.out, encoding={v: {"zlib": True} for v in ds.data_vars})
        print(f"Wrote {a.out}")

    if a.sems_dir:
        logs = read_sems_logs(a.logs_dir) if a.logs_dir else None
        s = read_sems_ccn(a.sems_dir, np.array([50.0, 100.0, 200.0]), logs)
        s = s[(s.index >= off.index.min()) & (s.index <= off.index.max() + pd.Timedelta("10min"))]
        L = pd.DataFrame(cumulative_above(off.to_numpy(), dp, np.array([50.0, 100.0, 200.0])), index=off.index,
                         columns=["c0", "c1", "c2"])
        s10 = s[["c0", "c1", "c2"]].groupby(s.index.floor("10min")).mean()
        # clear air at the FM-120 too (the SEMS samples partly through the CVI in cloud, unflagged)
        s10 = s10[(fm.LWC.reindex(s10.index, method="nearest", tolerance=pd.Timedelta("5min")) < a.lwc_clear).fillna(False).to_numpy()]
        j = L.join(s10, rsuffix="_sems", how="inner").dropna()
        jh = j.groupby(j.index.floor("1h")).mean()
        jh = jh[j.groupby(j.index.floor("1h")).size().reindex(jh.index) >= 3]
        for lab, J in (("10-min intervals", j), ("hourly means (>= 3 intervals)", jh)):
            print(f"\nLANL SMPS vs SEMS, clear air (LANL CVI off, FM-120 LWC < {a.lwc_clear}), {lab}: {len(J)}")
            for c, d in (("c0", 50), ("c1", 100), ("c2", 200)):
                J2 = J[(J[c] > 0) & (J[c + "_sems"] > 0)]
                if len(J2) > 5:
                    r = np.corrcoef(np.log(J2[c]), np.log(J2[c + "_sems"]))[0, 1]
                    print(f"    N(>{d} nm) LANL / SEMS  {q(J2[c] / J2[c + '_sems'])}   r(log) {r:.2f}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--lanl-dir", default="data/epcape_lanl")
    p.add_argument("--fm", default="data/epcape_soledad/epcape_fm120_5min_compact.csv")
    p.add_argument("--sems-dir", default=None, help="SEMS folder for the instrument comparison (optional)")
    p.add_argument("--logs-dir", default=None)
    p.add_argument("--out", default="results/epcape/epcape_soledad_lanl_smps_hourly.nc")
    p.add_argument("--ef", type=float, default=6.7, help="LANL nominal enhancement factor (100/15 lpm)")
    p.add_argument("--lwc-cloud", type=float, default=0.05)
    p.add_argument("--lwc-clear", type=float, default=0.01)
    p.add_argument("--min-n9", type=float, default=1.0, help="FM-120 droplets above the cut, cm-3, floor for closure")
    p.add_argument("--window-h", type=float, default=3.0)
    p.add_argument("--min-scans", type=int, default=6)
    p.add_argument("--min-cloud-frac", type=float, default=0.3)
    a = p.parse_args(argv)

    fm = read_fm(a.fm)
    smps, dp, sflag = read_lanl_sizer(a.lanl_dir, "SMPS")
    cpc = read_lanl_cpc(a.lanl_dir)
    print(f"FM-120 {fm.index.min()} - {fm.index.max()}; LANL SMPS {len(smps)} scans, {dp.min():.0f}-{dp.max():.0f} nm; "
          f"LANL CPC {len(cpc)} 10-s rows ({(cpc.flag == 1).sum()} on the CVI)")
    part1(a, fm, smps, dp, sflag, cpc)
    part2(a, fm, smps, dp, sflag)


if __name__ == "__main__":
    main()
