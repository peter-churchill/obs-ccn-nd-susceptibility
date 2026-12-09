#!/usr/bin/env python
"""EPCAPE Mt. Soledad, Virtanen-style in-cloud pairing: hourly FM-120 Nd with the aerosol of the same hour
from the inlet-switched SMPS of Petters et al. (doi:10.5439/2438498, datastream epc10denudedccnS2.b1).

Each 5-min SMPS record carries cvi_flag, the fraction of its seconds sampled through the counterflow virtual
impactor (CVI). For every hour with FM-120 cloud (cloud_frac >= --min-cloud-frac, as in epcape_build.py):

    residual     = mean of the hour's CVI scans          (cvi_flag >= --cvi-on), FM-120 in cloud at the scan
    interstitial = mean of the hour's isokinetic scans   (cvi_flag <= --cvi-off), FM-120 in cloud at the scan
    total        = residual / --ef + interstitial         (--component total, default; or residual)

CDNC is the FM-120 hourly mean in-cloud Nd. Output has the standard layout (CDNC, CCN(radius), cloud_frac),
so `arm_ena_nd_pnsd.py quicklook` runs on it; the residual and interstitial parts are stored separately.

Units: the file stores dN/dlnDp ("dN/dlogDp (natural log)"); it is converted to dN/dlog10Dp (x ln 10).
Diameters come from diameter_mobility_midpoints / _bounds (the diameter_mobility coordinate is all zero).
The mobility range is 30-360 nm (--dmin/--dmax): N(>D) below --dmin is left empty, not filled with N(>dmin).

The files carry no CVI enhancement factor. --ef divides the residual spectra (default 1 = take the file as
already corrected). Two checks are printed and stored per hour so that this can be judged:
  closure       residual number / FM-120 droplets above the CVI cut (~9 um, "CVI Cutoff Sum"): ~1 if the
                residual spectra are per droplet; ~EF (several) if they are still enhanced.
  inlet check   interstitial / residual N(>150 nm): ~0 if the isokinetic inlet excludes droplets (true
                interstitial); ~1 or more if it passes droplets (then the isokinetic scans are already the
                total, and residual + interstitial double counts: use --component interstitial).

Example
-------
python epcape_cvi_build.py --fm data/epcape_soledad/epcape_fm120_5min_compact.csv \\
    --smps-dir data/epcape_soledad/petters --out results/epcape/epcape_soledad_cvi.nc
python arm_ena_nd_pnsd.py quicklook results/epcape/epcape_soledad_cvi.nc --min-cloud-frac 0.8
Data: the authors ask users to consult them about interpretation before publication.
"""
import argparse
import glob
import os
import sys
import warnings
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from arm_ena_nd_pnsd import RADII_NM, cumulative_above  # noqa: E402
from epcape_build import read_fm  # noqa: E402

KNOWN_BAD = [("2023-05-09", "2023-05-13", "inlet blocked by silica gel (campaign report)"),
             ("2023-08-04", "2023-09-30", "CPC laser failing (campaign report, metadata)")]


def read_smps(folder, var, dmin, dmax):
    files = sorted(glob.glob(os.path.join(folder, "*.cdf")) + glob.glob(os.path.join(folder, "*.nc")))
    if not files:
        sys.exit(f"No .cdf/.nc files in {folder}")
    rows, cvi, qc, times, grid = [], [], [], [], None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for f in files:
            with xr.open_dataset(f, drop_variables=["inversion_matrix"]) as ds:
                if var not in ds:
                    sys.exit(f"{var} not in {os.path.basename(f)}; choose with --smps-var")
                dc = ds["diameter_mobility_midpoints"].values.astype(float)
                x = ds[var].values.astype(float) * np.log(10.0)        # dN/dlnDp -> dN/dlog10Dp
                o = np.argsort(dc)
                dc, x = dc[o], x[:, o]
                if grid is None:
                    grid = dc
                elif len(dc) != len(grid) or not np.allclose(dc, grid, rtol=0.01):
                    x = np.array([np.interp(np.log(grid), np.log(dc), r, left=np.nan, right=np.nan) for r in x])
                rows.append(x)
                cvi.append(ds["cvi_flag"].values.astype(float))
                qc.append(ds["qc_cpc_flag"].values.astype(float) if "qc_cpc_flag" in ds else np.zeros(len(x)))
                times.append(pd.DatetimeIndex(ds["time"].values))
    X = np.vstack(rows)
    X[X < 0] = np.nan
    keep = (grid >= dmin) & (grid <= dmax)
    t = times[0].append(times[1:]) if len(times) > 1 else times[0]
    s = pd.DataFrame(X[:, keep], index=t)
    meta = pd.DataFrame({"cvi": np.concatenate(cvi), "qc": np.concatenate(qc)}, index=t)
    o = np.argsort(s.index.values, kind="stable")
    s, meta = s.iloc[o], meta.iloc[o]
    dup = s.index.duplicated()
    return s[~dup], meta[~dup], grid[keep]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fm", required=True, help="FM-120 5-min CSV")
    p.add_argument("--smps-dir", required=True, help="folder with epc10denudedccnS2.b1.*.cdf")
    p.add_argument("--out", required=True)
    p.add_argument("--smps-var", default="dN_dlog_Dp_DMA_serial_0",
                   help="size distribution variable (also dN_dlog_Dp_DMA_count_0, *_2)")
    p.add_argument("--component", choices=["total", "residual", "interstitial"], default="total")
    p.add_argument("--ef", type=float, default=1.0, help="CVI enhancement factor to divide residuals by")
    p.add_argument("--cvi-on", type=float, default=0.9, help="cvi_flag at or above: residual scan")
    p.add_argument("--cvi-off", type=float, default=0.1, help="cvi_flag at or below: isokinetic scan")
    p.add_argument("--min-scans", type=int, default=2, help="scans of each needed component per hour")
    p.add_argument("--lwc-cloud", type=float, default=0.05, help="g m-3, FM-120 in cloud")
    p.add_argument("--min-cloud-frac", type=float, default=0.3)
    p.add_argument("--dmin", type=float, default=30.0, help="nm, lowest mobility diameter used")
    p.add_argument("--dmax", type=float, default=360.0, help="nm, highest mobility diameter used")
    p.add_argument("--keep-qc", action="store_true", help="keep scans with a non-zero CPC qc flag")
    p.add_argument("--no-known-bad", action="store_true", help="keep the periods in KNOWN_BAD")
    a = p.parse_args()

    fm = read_fm(a.fm)
    incl = fm["LWC"] >= a.lwc_cloud
    hourly = fm[incl].resample("1h").mean()
    hourly["cloud_frac"] = fm["LWC"].resample("1h").apply(lambda s: (s >= a.lwc_cloud).sum() / 12.0).reindex(hourly.index)
    hourly = hourly[hourly["cloud_frac"] >= a.min_cloud_frac]

    s, meta, dnm = read_smps(a.smps_dir, a.smps_var, a.dmin, a.dmax)
    n0 = len(s)
    bad = np.zeros(len(s), bool) if a.keep_qc else (np.nan_to_num(meta["qc"].to_numpy(), nan=0) != 0)
    if not a.no_known_bad:
        for t0, t1, why in KNOWN_BAD:
            m = (s.index >= t0) & (s.index < t1)
            bad |= m
            print(f"  excluded {t0} to {t1} ({why}): {m.sum()} scans")
    bad |= ~np.isfinite(s.to_numpy()).any(axis=1)
    s, meta = s[~bad], meta[~bad]
    lwc_at = fm["LWC"].reindex(s.index, method="nearest", tolerance=pd.Timedelta("5min")).to_numpy()
    in_cloud = np.nan_to_num(lwc_at, nan=0) >= a.lwc_cloud
    cv = meta["cvi"].to_numpy()
    is_res, is_int = in_cloud & (cv >= a.cvi_on), in_cloud & (cv <= a.cvi_off)
    print(f"SMPS ({a.smps_var}, {dnm.min():.0f}-{dnm.max():.0f} nm): {n0} scans, {len(s)} after qc and exclusions; "
          f"in cloud: {is_res.sum()} CVI, {is_int.sum()} isokinetic, {(in_cloud & ~is_res & ~is_int).sum()} mixed (dropped); "
          f"out of cloud on the CVI: {((~in_cloud) & (cv >= a.cvi_on)).sum()}")
    print(f"FM-120: {len(hourly)} hours with cloud_frac >= {a.min_cloud_frac}")

    cut_nm = 2.0 * RADII_NM
    X = s.to_numpy()
    hidx = s.index.floor("1h")
    fm9 = fm["N9"].reindex(s.index, method="nearest", tolerance=pd.Timedelta("5min")).to_numpy()
    lo = cut_nm < dnm[0] * 1.0001                            # cutoffs below the SMPS range
    rows = []
    need_r = a.component in ("total", "residual")
    need_i = a.component in ("total", "interstitial")
    for h, r in hourly.iterrows():
        mr, mi = is_res & (hidx == h), is_int & (hidx == h)
        if (need_r and mr.sum() < a.min_scans) or (need_i and mi.sum() < a.min_scans):
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            sr = np.nanmean(X[mr], axis=0) / a.ef if mr.any() else np.full(len(dnm), np.nan)
            si = np.nanmean(X[mi], axis=0) if mi.any() else np.full(len(dnm), np.nan)
        spec = {"total": np.nan_to_num(sr) + np.nan_to_num(si), "residual": sr, "interstitial": si}[a.component]
        cum = lambda x: cumulative_above(x[None, :], dnm, cut_nm, None)[0]          # noqa: E731
        ccn = cum(spec)
        ccn[lo] = np.nan
        n_at = lambda x, d: float(cumulative_above(x[None, :], dnm, np.array([d]), None)[0][0]) if np.isfinite(x).any() else np.nan  # noqa: E731
        rows.append({"time": h, "Nd": r["Nd"], "cloud_frac": r["cloud_frac"], "LWC": r["LWC"], "ED": r["ED"],
                     "N9_hour": r["N9"], "n_res_scans": mr.sum(), "n_int_scans": mi.sum(),
                     "N_res": n_at(sr, dnm[0]), "N_int": n_at(si, dnm[0]),
                     "N150_res": n_at(sr, 150.0), "N150_int": n_at(si, 150.0),
                     "N9_res_scans": float(np.nanmean(fm9[mr])) if mr.any() else np.nan,
                     "_ccn": ccn, "_ccn_r": cum(np.nan_to_num(sr)), "_ccn_i": cum(np.nan_to_num(si)),
                     "_sr": sr, "_si": si})
    if not rows:
        sys.exit("No cloudy hour has enough scans of each component; lower --min-scans or use --component.")
    d = pd.DataFrame(rows).set_index("time")

    def rat(x, y, label):
        ok = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
        if ok.sum() < 3:
            print(f"  {label}: n/a ({ok.sum()} hours)")
            return
        q = x[ok] / y[ok]
        rho = pd.Series(x[ok]).corr(pd.Series(y[ok]), method="spearman")
        print(f"  {label}: median {np.median(q):.2f} (IQR {np.percentile(q, 25):.2f}-{np.percentile(q, 75):.2f}), "
              f"Spearman {rho:.2f}, {ok.sum()} hours")
    g = lambda k: d[k].to_numpy(float)   # noqa: E731
    print(f"Hours paired: {len(d)} (component {a.component}, EF {a.ef:g}); median Nd {d.Nd.median():.0f} cm-3")
    print("Checks:")
    rat(g("N_res"), g("N9_res_scans"), f"closure: residual N(>{dnm[0]:.0f} nm) / FM-120 droplets > 9 um")
    rat(g("N_res"), g("Nd"), "residual N / hourly FM-120 Nd")
    rat(g("N150_int"), g("N150_res"), "inlet: interstitial / residual N(>150 nm)")
    rat(g("N_res"), g("N_res") + np.nan_to_num(g("N_int")), "residual / (residual + interstitial)")

    t = d.index.values
    stack = lambda k: np.vstack(d[k].to_numpy())   # noqa: E731
    ds = xr.Dataset(
        {"CDNC": ("time", g("Nd"), {"units": "cm-3", "long_name": "FM-120 Nd, hourly mean of in-cloud 5-min samples"}),
         "CCN": (("time", "radius"), stack("_ccn"), {"units": "cm-3", "long_name": f"N(D > 2*radius), in-cloud {a.component} (CVI pairing)"}),
         "CCN_res": (("time", "radius"), stack("_ccn_r"), {"units": "cm-3", "long_name": f"residual N(D > 2*radius), / EF {a.ef:g}"}),
         "CCN_int": (("time", "radius"), stack("_ccn_i"), {"units": "cm-3", "long_name": "interstitial (isokinetic, in cloud) N(D > 2*radius)"}),
         "dNdlogDp_res": (("time", "aerosol_diameter"), stack("_sr"), {"units": "cm-3"}),
         "dNdlogDp_int": (("time", "aerosol_diameter"), stack("_si"), {"units": "cm-3"}),
         "cloud_frac": ("time", g("cloud_frac"), {"units": "1"}),
         **{k: ("time", g(k)) for k in ("LWC", "ED", "N9_hour", "n_res_scans", "n_int_scans", "N_res", "N_int",
                                         "N150_res", "N150_int", "N9_res_scans")}},
        coords={"time": t, "radius": ("radius", RADII_NM, {"units": "nm"}),
                "diameter": ("radius", cut_nm, {"units": "nm"}),
                "aerosol_diameter": ("aerosol_diameter", dnm, {"units": "nm"})},
        attrs={"site": f"EPCAPE Mt. Soledad (in-cloud CVI pairing, {a.component})",
               "nd_source": "FM-120, doi:10.6075/J0NG4RMV",
               "aerosol_source": f"Petters et al. SMPS ({a.smps_var}), doi:10.5439/2438498, inlet from cvi_flag",
               "settings": " ".join(f"{k}={v}" for k, v in vars(a).items() if k not in ("fm", "smps_dir", "out")),
               "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "note": "Authors ask users to consult them about interpretation before publication."})
    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    ds.to_netcdf(a.out, encoding={v: {"zlib": True} for v in ds.data_vars})
    print(f"Wrote {a.out}. Run: python arm_ena_nd_pnsd.py quicklook {a.out} --min-cloud-frac 0.8")


if __name__ == "__main__":
    main()
