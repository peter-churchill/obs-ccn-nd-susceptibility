#!/usr/bin/env python
"""Pair in-cloud droplet number with below-cloud aerosol from ARM G-1 aircraft data.

Inputs (one folder each, files from arm_ena_nd_pnsd.py download):
    --cloud-dir    <site>aafmergedcldsdF1.c1  merged FCDP+2DS+HVPS size distribution, 1 Hz
                   (or <site>aaffcdpF1.c1 for campaigns without the merged product)
    --aerosol-dir  <site>aafmergedaerosolsdF1.c1  merged FIMS/PCASP/CAS size distribution, 1 Hz
                   with cloud_flag and cvi_flag; or a single probe for campaigns without it:
                   <site>aafuhsasF1.b1 (60-1000 nm), <site>aaffimsF1.b1 (10-~500 nm, heated_flag
                   used), <site>aafpcaspF1.b1 (~100-3000 nm, cloud_flag and data_flag used)

Method, per flight:
 1. In-cloud seconds: droplet number (2-50 um, so drizzle is excluded) >= --min-nd and
    liquid water content (from the same distribution) >= --min-lwc.
 2. Cloud passes: runs of in-cloud seconds (gaps up to --gap s), at least --seg-min s long.
    Nd of a pass = median over its seconds.
 3. Local cloud base = 5th percentile of in-cloud altitudes within +/- --max-dt of the pass.
    Keep passes no more than --max-above-base above that base (Nd is best defined near base).
 4. Below-cloud aerosol: seconds with cloud_flag == 0 and cvi_flag == 0 (isokinetic inlet),
    below base - --below-margin, within +/- --max-dt and --max-dist km of the pass.
    Need at least --min-aer s. The aerosol of a pass = mean size distribution of those seconds (--aer-stat;
    the median of sparse 1-Hz counts, e.g. wing UHSAS/PCASP, collapses to 0 or one count per bin).
 5. N(D > cutoff) on the same cutoff grid as the ground sites.

With --met-dir (found automatically for every --format when the campaign has a merged met file), each pass
also gets what a parcel model needs (see aircraft_met.py):
 6. w(time, w_sample): the 1-Hz vertical wind during the pass (in cloud, near base), with sigma_w and w_mean.
 7. cloud_base_temperature [K] and cloud_base_pressure [hPa]: median of the met seconds within --base-band m
    of the local cloud base (same time and distance window as the aerosol), else the pass mean carried down
    to the base (6 K/km and hypsometric); base_tp_source says which.
 8. ams_org/so4/nh4/no3/chl [ug m-3, as stored]: median over the same below-cloud seconds as the aerosol,
    when the campaign has an AMS and at least --min-ams of those seconds have valid AMS data.

With --aerosol-pairing cvi (ARM G-1, NCAR RAF, NASA ACTIVATE; see aircraft_cvi.py) the aerosol of a pass is instead taken in cloud,
in the same air, as in Virtanen et al. (2025): droplet residuals from the CVI inlet (raw FIMS / enhancement factor)
plus the interstitial FIMS from the isokinetic inlet, within --cvi-dt s and --cvi-dist km of the pass; steps 4 and 8
are skipped and a residual-number closure check is stored per pass.

Output has the same layout as the other builds (CDNC, CCN(radius), cloud_frac = 1), one row
per cloud pass, so `arm_ena_nd_pnsd.py quicklook` runs on it unchanged. The day-block
bootstrap there resamples whole flights (one flight per day).

Aerosol seconds near droplets (>= --clear-nd cm-3 within 2 s, from the cloud probe) are
always dropped, so single probes without a cloud flag are usable.

Examples
--------
python aircraft_build.py --cloud-dir data/aircraft/ace-ena/enaaafmergedcldsdF1.c1 \\
    --aerosol-dir data/aircraft/ace-ena/enaaafmergedaerosolsdF1.c1 \\
    --site-name "ACE-ENA aircraft (G-1)" --out results/aircraft/ace-ena_aircraft.nc
python aircraft_build.py --cloud-dir data/aircraft/acapex/acxaaffcdpF1.c1 \\
    --aerosol-dir data/aircraft/acapex/acxaafuhsasF1.b1 \\
    --site-name "ACAPEX aircraft (G-1, UHSAS)" --out results/aircraft/acapex_aircraft_uhsas.nc
python aircraft_build.py --format activate --cloud-dir data/aircraft/activate/cloud \\
    --aerosol-dir data/aircraft/activate/aerosol --site-name "ACTIVATE (HU-25 Falcon)" \\
    --out results/aircraft/activate_aircraft.nc
(ACTIVATE: FCDP 3-50 um droplets; SMPS 3-94 nm + LAS 94-3490 nm dry aerosol converted to ambient;
 CVI-inlet seconds dropped; see activate_reader.py)
python aircraft_build.py --format ncar --cloud-dir data/aircraft/socrates/lrt --aerosol-dir data/aircraft/socrates/lrt \\
    --site-name "SOCRATES (NSF/NCAR GV)" --out results/aircraft/socrates_aircraft.nc
(NSF/NCAR LRT files hold every probe: CDP (or FSSP) droplets and UHSAS (or PCASP) aerosol; see ncar_reader.py)
python aircraft_build.py --format atom --cloud-dir data/aircraft/atom/ATom_merge_V2_1925 \\
    --aerosol-dir data/aircraft/atom/ATom_Aerosol_Properties_V2_2111 --site-name "ATom (DC-8)" \\
    --out results/aircraft/atom_aircraft.nc --met-dir none
python aircraft_build.py --format cirpas --cloud-dir data/aircraft/cirpas/E-PEACE --aerosol-dir data/aircraft/cirpas/E-PEACE \\
    --site-name "E-PEACE (CIRPAS Twin Otter)" --out results/aircraft/cirpas_e-peace.nc --met-dir none
python aircraft_build.py --format racoro --cloud-dir data/aircraft/racoro/jonsson-cas \\
    --aerosol-dir data/aircraft/racoro/jonsson-pcasp --site-name "RACORO (CIRPAS Twin Otter, PCASP)" \\
    --out results/aircraft/racoro_aircraft_pcasp.nc --met-dir none --clear-nd 10
(RACORO: 10-Hz CAS, PCASP, position and PVM LWC from the comstock merged files; see racoro_reader.py)
(CIRPAS Twin Otter, Sorooshian et al. 2018 data set: one campaign per build; see cirpas_reader.py)
(ATom: CAPS 1-50 um count in liquid cloud as Nd, no per-bin droplet spectrum; 60-s merged AMP spectrum; see atom_reader.py)
"""
import argparse
import glob
import os
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from arm_ena_nd_pnsd import RADII_NM, cumulative_above  # noqa: E402
from aircraft_met import read_met, default_met_dir  # noqa: E402
from aircraft_cvi import CVIPairing, NCARCVIPairing, ActivateCVIPairing, CVI_OUT  # noqa: E402


def _diam_um(ds, dim):
    """Bin edges and centres in micrometres from <dim>_bounds (units guessed if missing)."""
    b = ds[f"{dim}_bounds"].values.astype(float)
    units = str(ds[dim].attrs.get("units", ds[f"{dim}_bounds"].attrs.get("units", ""))).lower()
    if "nm" in units:
        b = b / 1000.0
    elif "um" in units or "µm" in units or "micro" in units:
        pass
    elif "m" == units.strip():
        b = b * 1e6
    elif np.nanmax(b) > 5000:          # no units: nm if the top edge is huge for an aerosol probe
        b = b / 1000.0
    return b, np.sqrt(b[:, 0] * b[:, 1])


def read_cloud(folder, dmin, dmax):
    """1-Hz droplet number (cm-3) and LWC (g m-3) for dmin-dmax um, plus position."""
    files = sorted(glob.glob(os.path.join(folder, "*.nc")) + glob.glob(os.path.join(folder, "*.cdf")))
    if not files:
        sys.exit(f"No files in {folder}")
    parts = []
    for f in files:
        with xr.open_dataset(f) as ds:
            b, dc = _diam_um(ds, "optical_diameter")
            n = ds["number_concentration"].values.astype(float)        # count/L/um
            n[n < 0] = np.nan
            units = str(ds["number_concentration"].attrs.get("units", "")).lower()
            per_um = "/um" in units or "um-1" in units or "/µm" in units
            lo, hi = np.maximum(b[:, 0], dmin), np.minimum(b[:, 1], dmax)
            w = np.clip(hi - lo, 0, None)                              # um of each bin inside the range
            if not per_um:                                             # per bin: weight by overlap fraction
                w = w / (b[:, 1] - b[:, 0])
            nd = np.nansum(n * w, axis=1) / 1000.0                     # count/L -> cm-3
            v = (np.pi / 6.0) * (dc * 1e-6) ** 3                       # m3 per droplet
            lwc = np.nansum(n * w * v, axis=1) * 1000.0 * 1e6          # (count/L)*m3 -> m3/m3 -> g/m3
            parts.append(pd.DataFrame({"Nd": nd, "LWC": lwc, "alt": ds["alt"].values,
                                       "lat": ds["lat"].values, "lon": ds["lon"].values},
                                      index=pd.DatetimeIndex(ds["time"].values)))
    c = pd.concat(parts).sort_index()
    return c[~c.index.duplicated()]


AER_FLAGS = ("cloud_flag", "cvi_flag", "heated_flag", "data_flag")   # 0 = keep


def read_aerosol(folder, cloud=None, clear_nd=1.0, pad_s=2, form="auto"):
    """1-Hz dN/dlogDp (cm-3) for clear-air seconds, plus position, on one diameter grid.

    Reads the merged aerosol product (number_concentration on geometric_diameter) and the
    single probes (UHSAS: size_distribution on diameter_optical; PCASP: size_distribution on
    optical_diameter; FIMS: number_concentration on geometric_diameter). Whether values are
    per bin or dN/dlogDp is decided per file from total_number_concentration when present,
    else from the long name. Seconds are dropped where any of AER_FLAGS is non-zero, and,
    when `cloud` (the droplet-probe series) is given, within pad_s of a second with droplet
    number >= clear_nd cm-3 (for probes without a cloud flag of their own).
    """
    files = sorted(glob.glob(os.path.join(folder, "*.nc")) + glob.glob(os.path.join(folder, "*.cdf")))
    if not files:
        sys.exit(f"No files in {folder}")
    frames, meta, grid, kept = [], [], None, {}
    for f in files:
        with xr.open_dataset(f) as ds:
            var = next(v for v in ("number_concentration", "size_distribution") if v in ds)
            dim = ds[var].dims[1]
            b, dc = _diam_um(ds, dim)
            a = ds[var].values.astype(float)
            a[a < 0] = np.nan
            dlog = np.log10(b[:, 1] / b[:, 0])
            name = (str(ds[var].attrs.get("long_name", "")) + " " + str(ds[var].attrs.get("units", ""))).lower()
            per_bin = "dlog" not in name
            if form != "auto":
                per_bin = form == "per-bin"
            elif "total_number_concentration" in ds:                      # decide from the file's own total
                tot = ds["total_number_concentration"].values.astype(float)
                good = np.isfinite(tot) & (tot > 0)
                if good.sum() > 10:
                    r_bin = np.nanmedian(np.nansum(a[good], axis=1) / tot[good])
                    r_dlog = np.nanmedian(np.nansum(a[good] * dlog, axis=1) / tot[good])
                    per_bin = abs(np.log(r_bin)) < abs(np.log(r_dlog))
            if per_bin:
                a = a / dlog[None, :]
            ok = np.ones(len(a), bool)
            for flag in AER_FLAGS:
                if flag in ds:
                    fk = np.nan_to_num(ds[flag].values.astype(float), nan=1) == 0
                    if fk.mean() > 0.05:                                # ignore a flag with an unexpected sense
                        ok &= fk
                        kept.setdefault(flag, []).append(fk.mean())
            t = pd.DatetimeIndex(ds["time"].values)
            if grid is None:
                grid = dc * 1000.0                                      # nm, from the first file
            if len(dc) != len(grid) or not np.allclose(dc * 1000.0, grid, rtol=0.02):           # interpolate onto the first grid
                a = np.array([np.interp(np.log10(grid), np.log10(dc * 1000.0), row, left=np.nan, right=np.nan) for row in a])
            frames.append(pd.DataFrame(a[ok], index=t[ok]))
            meta.append(pd.DataFrame({"alt": ds["alt"].values[ok], "lat": ds["lat"].values[ok],
                                      "lon": ds["lon"].values[ok]}, index=t[ok]))
    a = pd.concat(frames).sort_index()
    m = pd.concat(meta).sort_index()
    keep = ~a.index.duplicated()
    a, m = a[keep], m[keep]
    msg = ", ".join(f"{k} keeps {np.mean(v):.0%}" for k, v in kept.items()) or "no flags in file"
    how = "set by --aerosol-form" if form != "auto" else "auto-detected"
    print(f"Aerosol probe: {os.path.basename(os.path.normpath(folder))}; "
          f"values read as {'per-bin counts' if per_bin else 'dN/dlogDp'} ({how}); {msg}")
    if cloud is not None:
        wet = cloud.index[cloud["Nd"] >= clear_nd]
        if len(wet):
            ws = pd.Series(1, index=wet).resample("1s").max().fillna(0)
            ws = ws.rolling(2 * pad_s + 1, center=True, min_periods=1).max()
            hit = ws.reindex(a.index.floor("s")).fillna(0).to_numpy() > 0
            print(f"  droplet-probe cloud mask (Nd >= {clear_nd} cm-3, +/- {pad_s} s) removes {hit.mean():.0%} of aerosol seconds")
            a, m = a[~hit], m[~hit]
    return a, m, grid


def _km(lat1, lon1, lat2, lon2):
    p = np.pi / 180.0
    h = (np.sin((lat2 - lat1) * p / 2) ** 2
         + np.cos(lat1 * p) * np.cos(lat2 * p) * np.sin((lon2 - lon1) * p / 2) ** 2)
    return 2 * 6371.0 * np.arcsin(np.sqrt(h))


def cloud_passes(c, a):
    inc = (c["Nd"] >= a.min_nd) & (c["LWC"] >= a.min_lwc)
    if getattr(a, "min_cloud_temp", None) is not None:
        if "T_C" not in c:
            sys.exit("--min-cloud-temp needs a static temperature (T_C) from the cloud reader; this --format has none")
        cold = inc & ~(c["T_C"] >= a.min_cloud_temp)
        print(f"  --min-cloud-temp {a.min_cloud_temp:g} C: {int(cold.sum())} of {int(inc.sum())} in-cloud s colder (or no T) dropped")
        inc = inc & (c["T_C"] >= a.min_cloud_temp)
    s = c[inc]
    if s.empty:
        return pd.DataFrame()
    gap = s.index.to_series().diff().dt.total_seconds().fillna(1e9) > a.gap
    sid = gap.cumsum().to_numpy()
    rows = []
    for k in np.unique(sid):
        g = s[sid == k]
        dur = (g.index[-1] - g.index[0]).total_seconds() + 1
        if len(g) < a.seg_min:
            continue
        rows.append({"t_start": g.index[0], "t_end": g.index[-1],
                     "time": (g.index[0] + (g.index[-1] - g.index[0]) / 2).floor("s"), "Nd": g["Nd"].mean() if a.nd_stat == "mean" else g["Nd"].median(),
                     "Nd_iqr_ratio": g["Nd"].quantile(.75) / max(g["Nd"].quantile(.25), 1e-9),
                     "LWC": g["LWC"].median(), "alt": g["alt"].median(), "lat": g["lat"].median(),
                     "lon": g["lon"].median(), "duration_s": dur, "n_s": len(g)})
    p = pd.DataFrame(rows)
    if p.empty:
        return p
    inc_alt = s["alt"]
    base = []
    for t in p["time"]:
        w = inc_alt[(inc_alt.index >= t - pd.Timedelta(seconds=a.max_dt)) &
                    (inc_alt.index <= t + pd.Timedelta(seconds=a.max_dt))]
        base.append(np.nanpercentile(w, 5))
    p["cloud_base"] = base
    p["above_base"] = p["alt"] - p["cloud_base"]
    return p[p["above_base"] <= a.max_above_base].reset_index(drop=True)

MET_VARS = {
    "sigma_w": {"units": "m s-1", "long_name": "std of the 1-Hz vertical wind during the pass"},
    "w_mean": {"units": "m s-1", "long_name": "mean vertical wind during the pass"},
    "n_w": {"units": "1", "long_name": "1-Hz vertical-wind samples during the pass"},
    "cloud_base_temperature": {"units": "K", "long_name": "static temperature at the local cloud base"},
    "cloud_base_pressure": {"units": "hPa", "long_name": "static pressure at the local cloud base"},
    **{f"ams_{sp}": {"units": "ug m-3 (as stored: STP for NASA merges)",
                     "long_name": f"AMS {sp}, median over the below-cloud aerosol seconds"}
       for sp in ("org", "so4", "nh4", "no3", "chl")},
    "n_ams_s": {"units": "1", "long_name": "below-cloud seconds with valid AMS"},
}


def met_for_pass(met, r, aer_times, a):
    """Vertical wind during the pass, cloud-base T and p, and below-cloud AMS for one cloud pass."""
    nan = float("nan")
    out = {k: nan for k in MET_VARS}
    out.update(base_tp_source="none", _w=np.array([]))
    if met is None:
        return out
    # vertical wind: 1-Hz samples during the pass (in cloud, within --max-above-base of the base)
    w = met["w"][(met.index >= r.t_start) & (met.index <= r.t_end)].dropna().to_numpy()
    if len(w) > a.max_w_samples:
        w = w[np.linspace(0, len(w) - 1, a.max_w_samples).astype(int)]
    if len(w) >= 3:
        out.update(sigma_w=float(np.std(w)), w_mean=float(np.mean(w)), n_w=float(len(w)), _w=w)
    # cloud-base T and p: met seconds within --base-band of the local base, same time and distance window
    tw = (met.index >= r.time - pd.Timedelta(seconds=a.max_dt)) & (met.index <= r.time + pd.Timedelta(seconds=a.max_dt))
    band = tw & (np.abs(met["alt"].to_numpy() - r.cloud_base) <= a.base_band)
    if band.any():
        band &= _km(r.lat, r.lon, met["lat"].to_numpy(), met["lon"].to_numpy()) <= a.max_dist
    tb, pb = met["T"].to_numpy()[band], met["P"].to_numpy()[band]
    if np.isfinite(tb).sum() >= 5 and np.isfinite(pb).sum() >= 5:
        out.update(cloud_base_temperature=float(np.nanmedian(tb)), cloud_base_pressure=float(np.nanmedian(pb)),
                   base_tp_source="base_band")
    else:                                        # carry the pass mean down to the base
        inp = (met.index >= r.t_start) & (met.index <= r.t_end)
        tp, pp = np.nanmedian(met["T"].to_numpy()[inp]) if inp.any() else nan, \
            np.nanmedian(met["P"].to_numpy()[inp]) if inp.any() else nan
        if np.isfinite(tp) and np.isfinite(pp):
            dz = max(float(r.above_base), 0.0)
            out.update(cloud_base_temperature=float(tp + 0.006 * dz),
                       cloud_base_pressure=float(pp * np.exp(9.80665 * dz / (287.05 * (tp + 0.003 * dz)))),
                       base_tp_source="pass_mean_to_base")
    # AMS over the same below-cloud seconds as the aerosol
    if "ams_ok" in met and met["ams_ok"].any():
        m = met.reindex(aer_times.floor("s"))
        ok = m["ams_ok"].fillna(False).to_numpy(bool) & np.isfinite(m["ams_so4"].to_numpy(float)) \
            & np.isfinite(m["ams_org"].to_numpy(float))
        out["n_ams_s"] = float(ok.sum())
        if ok.sum() >= a.min_ams:
            for sp in ("org", "so4", "nh4", "no3", "chl"):
                out[f"ams_{sp}"] = float(np.nanmedian(m[f"ams_{sp}"].to_numpy(float)[ok]))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cloud-dir", required=True)
    ap.add_argument("--aerosol-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--site-name", required=True)
    ap.add_argument("--nd-dmin", type=float, default=2.0, help="um")
    ap.add_argument("--nd-dmax", type=float, default=50.0, help="um (excludes drizzle)")
    ap.add_argument("--min-nd", type=float, default=10.0, help="cm-3, in-cloud threshold")
    ap.add_argument("--min-lwc", type=float, default=0.05, help="g m-3, in-cloud threshold")
    ap.add_argument("--max-nd", type=float, default=None,
                    help="cm-3: 1-Hz droplet numbers above this are probe glitches and set missing (Nd and LWC) "
                         "before passes are found; counts printed per flight day (default: off)")
    ap.add_argument("--gap", type=float, default=5.0, help="s, gap allowed inside a cloud pass")
    ap.add_argument("--seg-min", type=int, default=10, help="s, minimum in-cloud seconds per pass")
    ap.add_argument("--min-cloud-temp", type=float, default=None,
                    help="deg C; keep only in-cloud seconds at or above this static temperature (liquid-only test for "
                         "mixed-phase regimes; needs T_C from the reader: --format ncar)")
    ap.add_argument("--max-above-base", type=float, default=300.0, help="m above local cloud base")
    ap.add_argument("--max-dt", type=float, default=1800.0, help="s, time window for base and aerosol")
    ap.add_argument("--max-dist", type=float, default=50.0, help="km between pass and aerosol samples")
    ap.add_argument("--below-margin", type=float, default=50.0, help="m below cloud base for aerosol")
    ap.add_argument("--min-aer", type=int, default=30, help="s of below-cloud aerosol required")
    ap.add_argument("--max-dndlogdp", type=float, default=1e5,
                    help="cm-3; a 1-Hz aerosol second with dN/dlogDp above this at any size >= 100 nm is dropped "
                         "(fill values, zero-flow seconds); one such second dominates a pass mean")
    ap.add_argument("--aerosol-form", choices=["auto", "per-bin", "dndlogdp"], default="auto",
                    help="how the aerosol file stores its size distribution; auto uses the file's total "
                         "concentration when present, else the long name")
    ap.add_argument("--clear-nd", type=float, default=1.0,
                    help="cm-3; drop aerosol seconds within 2 s of droplets above this (0 = off)")
    ap.add_argument("--format", choices=["arm", "activate", "naames", "camp2ex", "oracles", "ncar", "tcap", "atom", "cirpas", "racoro"], default="arm",
                    help="arm: ARM netCDF (default); activate: NASA ACTIVATE ICARTT files "
                         "(FCDP in --cloud-dir, LAS/SMPS/InletFlag in --aerosol-dir, 1-s merges in --merge-dir); "
                         "naames / camp2ex: NASA LaRC LARGE files (CDP + CloudFlag in --cloud-dir, SMPS/LAS in --aerosol-dir, "
                         "HSKPING in --merge-dir), see larc_reader.py")
    ap.add_argument("--ncar-cloud-probe", choices=["cdp", "fssp"], default="cdp", help="NSF/NCAR files: droplet probe")
    ap.add_argument("--ncar-aerosol-probe", choices=["uhsas", "pcasp"], default="uhsas", help="NSF/NCAR files: aerosol probe")
    ap.add_argument("--ncar-cloud-var", default=None, help="NSF/NCAR files: force a variable, e.g. CONCD_LWOI")
    ap.add_argument("--ncar-aerosol-var", default=None, help="NSF/NCAR files: force a variable, e.g. CUHSAS_RWOOU")
    ap.add_argument("--cirpas-cloud-probe", choices=["auto", "cdp", "casf", "fssp"], default="auto",
                    help="CIRPAS Twin Otter (--format cirpas): droplet probe; auto = CDP, else CASF, else FSSP")
    ap.add_argument("--cirpas-aerosol", choices=["auto", "smps", "pcasp"], default="auto",
                    help="CIRPAS Twin Otter: aerosol; auto = SMPS where the campaign has one (MASE I/II, E-PEACE, NiCE, BOAS), else PCASP")
    ap.add_argument("--racoro-aerosol", choices=["pcasp", "dma"], default="pcasp",
                    help="RACORO (--format racoro): aerosol sizer; pcasp (--aerosol-dir .../jonsson-pcasp) or dma (--aerosol-dir .../collins-dma)")
    ap.add_argument("--merge-dir", default=None,
                    help="ACTIVATE 1-s merge folder for position (default: <cloud-dir>/../merge)")
    ap.add_argument("--aer-stat", choices=["mean", "median"], default="mean",
                    help="how the below-cloud seconds of a pass are combined into its size distribution (mean: "
                         "counting statistics; the bin-wise median of sparse 1-Hz counts is 0 or a single count)")
    ap.add_argument("--nd-stat", choices=["mean", "median"], default="mean",
                    help="how the 1-Hz in-cloud seconds of a pass are combined into its Nd (mean = in-cloud average as in the models; at ENA the hourly-mean NDROP matched the aircraft, the median was about 40 per cent low)")
    ap.add_argument("--met-dir", default=None,
                    help="folder with the 1-Hz vertical wind, static T/p and AMS (default: found per --format, "
                         "e.g. <campaign>/*aafmergedF1.c1 for ARM, the merge folder for NASA, the LRT files for NCAR); "
                         "'none' to skip")
    ap.add_argument("--base-band", type=float, default=30.0, help="m around cloud base for the base T and p")
    ap.add_argument("--max-w-samples", type=int, default=600, help="1-Hz w samples kept per pass")
    ap.add_argument("--min-ams", type=int, default=10, help="below-cloud seconds with valid AMS needed for a pass")
    ap.add_argument("--activate-stp", action="store_true",
                    help="ACTIVATE: keep aerosol at STP instead of converting to ambient")
    ap.add_argument("--aerosol-pairing", choices=["below", "cvi"], default="below",
                    help="below: clear-air isokinetic aerosol below cloud base (default); cvi: in-cloud residuals (CVI) "
                         "+ interstitial aerosol in the same pass; ARM G-1, NCAR RAF (--format ncar) or ACTIVATE (--format activate)")
    ap.add_argument("--fims-dir", default=None, help="cvi: raw FIMS folder (default <campaign>/*aaffimsF1.b1)")
    ap.add_argument("--cvi-dir", default=None,
                    help="cvi: inlet state folder (default <campaign>/*aafinletcviF1.c1, else the merged met file)")
    ap.add_argument("--cvi-component", choices=["total", "residual", "interstitial"], default="total",
                    help="cvi: aerosol = residual + interstitial (total inlet, as Virtanen et al.), residuals only, or the "
                         "isokinetic in-cloud sample only (the total, if that inlet also takes in droplets)")
    ap.add_argument("--cvi-dt", type=float, default=300.0, help="cvi: s before the pass start / after its end")
    ap.add_argument("--cvi-dist", type=float, default=20.0, help="cvi: km from the pass")
    ap.add_argument("--min-cvi", type=int, default=10, help="cvi: seconds needed for each component")
    ap.add_argument("--cvi-settle", type=int, default=5, help="cvi: s after an inlet switch that are dropped")
    ap.add_argument("--cvi-cloud-pad", type=int, default=2, help="cvi: s of cloud needed on each side of a second")
    ap.add_argument("--cvi-ef-min", type=float, default=1.5, help="cvi: lowest enhancement factor accepted")
    ap.add_argument("--cvi-min-bin-cover", type=float, default=0.9,
                    help="cvi: drop FIMS bins finite in fewer than this share of the in-cloud seconds")
    ap.add_argument("--cvi-ef-max", type=float, default=100.0, help="cvi: highest enhancement factor accepted")
    ap.add_argument("--activate-cvi-ef", type=float, default=1.0,
                    help="cvi, ACTIVATE: factor the LAS residuals are divided by (no EF is distributed; the in-cloud "
                         "closure suggests the LAS file is already corrected, so 1)")
    ap.add_argument("--cvi-cut-um", type=float, default=None,
                    help="cvi, ACTIVATE: CVI cut diameter (um) for the droplets-above-cut closure (not in the files)")
    a = ap.parse_args()
    cvi = a.aerosol_pairing == "cvi"

    if a.format == "activate":
        from activate_reader import read_cloud_activate, read_aerosol_activate
        mdir = a.merge_dir or os.path.join(os.path.dirname(os.path.normpath(a.cloud_dir)), "merge")
        c = read_cloud_activate(a.cloud_dir, a.nd_dmin, a.nd_dmax, mdir)
        if not cvi:
            aer, am, dnm = read_aerosol_activate(a.aerosol_dir, mdir, cloud=c if a.clear_nd > 0 else None,
                                                 clear_nd=a.clear_nd, stp=a.activate_stp)
    elif a.format == "tcap":
        from tcap_reader import read_cloud_tcap, read_aerosol_tcap
        mdir = a.merge_dir or os.path.join(os.path.dirname(os.path.normpath(a.cloud_dir)), "iwg1")
        c = read_cloud_tcap(a.cloud_dir, a.nd_dmin, a.nd_dmax, mdir)
        if not cvi:
            bins_file = os.path.join(os.path.dirname(os.path.normpath(a.cloud_dir)), "docs", "uhsas_bins_TCAP2013.txt")
            aer, am, dnm = read_aerosol_tcap(a.aerosol_dir, mdir, cloud=c if a.clear_nd > 0 else None,
                                             clear_nd=a.clear_nd, bins_file=bins_file)
    elif a.format == "racoro":
        from racoro_reader import read_cloud_racoro, read_aerosol_racoro
        c = read_cloud_racoro(a.cloud_dir, a.nd_dmin, a.nd_dmax, merged_dir=a.merge_dir)
        if not cvi:
            aer, am, dnm = read_aerosol_racoro(a.aerosol_dir, merged_dir=a.merge_dir, cloud=c, clear_nd=a.clear_nd,
                                               which=a.racoro_aerosol)
    elif a.format == "cirpas":
        from cirpas_reader import read_cloud_cirpas, read_aerosol_cirpas
        c = read_cloud_cirpas(a.cloud_dir, a.nd_dmin, a.nd_dmax, probe=a.cirpas_cloud_probe)
        if not cvi:
            aer, am, dnm = read_aerosol_cirpas(a.aerosol_dir, cloud=c, clear_nd=a.clear_nd, which=a.cirpas_aerosol)
    elif a.format == "atom":
        from atom_reader import read_cloud_atom, read_aerosol_atom
        c = read_cloud_atom(a.cloud_dir)
        if not cvi:
            aer, am, dnm = read_aerosol_atom(a.aerosol_dir, cloud=c, stp=a.activate_stp)
    elif a.format in ("naames", "camp2ex"):
        from larc_reader import read_cloud_larc, read_aerosol_larc, CAMPAIGNS
        mdir = a.merge_dir or os.path.join(os.path.dirname(os.path.normpath(a.cloud_dir)), CAMPAIGNS[a.format]["nav_dir"])
        c = read_cloud_larc(a.format, a.cloud_dir, a.nd_dmin, a.nd_dmax, mdir)
        aer, am, dnm = read_aerosol_larc(a.format, a.aerosol_dir, mdir, cloud_dir=a.cloud_dir,
                                         cloud=c if a.clear_nd > 0 else None, clear_nd=a.clear_nd, stp=a.activate_stp)
    elif a.format == "oracles":
        from oracles_reader import read_cloud_oracles, read_aerosol_oracles
        mdir = a.merge_dir or os.path.join(os.path.dirname(os.path.normpath(a.cloud_dir)), "ORACLES_MetNav_AircraftInSitu_Data")
        c = read_cloud_oracles(a.cloud_dir, a.nd_dmin, a.nd_dmax, mdir)
        aer, am, dnm = read_aerosol_oracles(a.aerosol_dir, mdir, cloud=c if a.clear_nd > 0 else None,
                                            clear_nd=a.clear_nd, stp=a.activate_stp)
    elif a.format == "ncar":
        from ncar_reader import read_cloud_ncar, read_aerosol_ncar
        c = read_cloud_ncar(a.cloud_dir, a.nd_dmin, a.nd_dmax, probe=a.ncar_cloud_probe, var=a.ncar_cloud_var)
        aer, am, dnm = read_aerosol_ncar(a.aerosol_dir, cloud=c if a.clear_nd > 0 else None, clear_nd=a.clear_nd,
                                         probe=a.ncar_aerosol_probe, var=a.ncar_aerosol_var)
    else:
        c = read_cloud(a.cloud_dir, a.nd_dmin, a.nd_dmax)
        if not cvi:
            aer, am, dnm = read_aerosol(a.aerosol_dir, cloud=c if a.clear_nd > 0 else None, clear_nd=a.clear_nd,
                                        form=a.aerosol_form)
    mdir_met = a.met_dir if (a.met_dir or "").lower() not in ("", "none") else default_met_dir(a.format, a.cloud_dir, a.merge_dir)
    cv = None
    if cvi:
        cv = (NCARCVIPairing(a, c) if a.format == "ncar" else ActivateCVIPairing(a, c) if a.format == "activate"
              else CVIPairing(a, c, read_aerosol, read_cloud, mdir_met))
        dnm = cv.dnm
    else:
        bad = (aer.to_numpy()[:, dnm >= 100] > a.max_dndlogdp).any(axis=1)
        if bad.any():
            aer.loc[bad, :] = np.nan
            print(f"Aerosol: dropped {int(bad.sum())} of {len(aer)} s with dN/dlogDp > {a.max_dndlogdp:g} cm-3 at >= 100 nm")
        aer_ok = np.isfinite(aer.to_numpy()).any(axis=1)
        tot = aer.to_numpy() * np.gradient(np.log10(dnm))[None, :]
        print(f"Aerosol: {len(aer)} clear-air s, {dnm.min():.1f}-{dnm.max():.0f} nm, "
              f"median N_tot {np.nanmedian(np.nansum(tot, axis=1)):.0f} cm-3 over the probe's range")
    if a.max_nd:
        hi = c["Nd"] > a.max_nd
        if hi.any():
            byday = c.index[hi].normalize().value_counts().sort_index()
            print(f"Cloud probe: --max-nd {a.max_nd:g}: {int(hi.sum())} s set missing; by flight day: "
                  + ", ".join(f"{d:%Y-%m-%d} {n}" for d, n in byday.items()))
            c.loc[hi, ["Nd", "LWC"]] = np.nan
        else:
            print(f"Cloud probe: --max-nd {a.max_nd:g}: no second above it")
    print(f"Cloud probe: {len(c)} s on {c.index.normalize().nunique()} flights; "
          f"in cloud (Nd >= {a.min_nd}, LWC >= {a.min_lwc}): {((c.Nd >= a.min_nd) & (c.LWC >= a.min_lwc)).sum()} s; "
          f"median in-cloud Nd {c.Nd[(c.Nd >= a.min_nd) & (c.LWC >= a.min_lwc)].median():.0f} cm-3")

    p = cloud_passes(c, a)
    if p.empty:
        sys.exit("No cloud passes found.")
    met = None
    if (a.met_dir or "").lower() != "none":
        met = read_met(mdir_met)
    if met is not None:
        pos = c[["alt", "lat", "lon"]].copy()
        pos.index = pos.index.floor("s")
        pos = pos[~pos.index.duplicated()]
        met = met.join(pos, how="left")
        if met["alt"].isna().all():
            print("  met: no position match with the cloud probe; base T/p from the pass mean only")
    print(f"Cloud passes within {a.max_above_base:.0f} m of base: {len(p)}")
    cut_nm = 2.0 * RADII_NM
    rows, ccn_rows, pnsd, wsamp, spec_res, spec_int = [], [], [], [], [], []
    for _, r in p.iterrows():
        if cv is None:
            tw = (am.index >= r.time - pd.Timedelta(seconds=a.max_dt)) & (am.index <= r.time + pd.Timedelta(seconds=a.max_dt))
            below = am["alt"].to_numpy() <= r.cloud_base - a.below_margin
            near = _km(r.lat, r.lon, am["lat"].to_numpy(), am["lon"].to_numpy()) <= a.max_dist
            sel = tw & below & near & aer_ok
            if sel.sum() < a.min_aer:
                continue
            med = (np.nanmean if a.aer_stat == "mean" else np.nanmedian)(aer.to_numpy()[sel], axis=0)
            dts = np.abs((am.index[sel] - r.time).total_seconds())
            extra = {"n_aer_s": int(sel.sum()), "aer_alt": float(np.nanmedian(am["alt"].to_numpy()[sel])),
                     "aer_dt_s": float(np.median(dts)),
                     "aer_dist_km": float(np.median(_km(r.lat, r.lon, am["lat"].to_numpy()[sel], am["lon"].to_numpy()[sel])))}
            aer_times = am.index[sel]
        else:
            got = cv.for_pass(r)
            if got is None:
                continue
            med, extra = got
            spec_res.append(extra.pop("_spec_res"))
            spec_int.append(extra.pop("_spec_int"))
            aer_times = pd.DatetimeIndex([])        # no below-cloud AMS for in-cloud pairing
        ccn = cumulative_above(med[None, :], dnm, cut_nm, None)[0]
        band = cumulative_above(med[None, :], dnm, np.array([dnm.min(), 20.0, 70.0, 100.0, 500.0]), None)[0]
        rows.append({**r.to_dict(), **extra,
                     "N_tot": band[0], "N_aitken_20_100": band[1] - band[3],
                     "N70_500": band[2] - np.nan_to_num(band[4])})
        ccn_rows.append(ccn)
        pnsd.append(med)
        rows[-1].update(met_for_pass(met, r, aer_times, a))
        wsamp.append(rows[-1].pop("_w"))
    if not rows:
        sys.exit("No cloud pass has enough CVI and interstitial seconds; relax --cvi-dt / --cvi-dist / --min-cvi."
                 if cv else "No cloud pass has enough below-cloud aerosol nearby; relax --max-dt / --max-dist / --min-aer.")
    d = pd.DataFrame(rows)
    t = pd.DatetimeIndex(d["time"])
    order = np.argsort(t.values)
    d, t = d.iloc[order].reset_index(drop=True), t[order]
    ccn = np.array(ccn_rows)[order]
    pnsd = np.array(pnsd)[order]
    wsamp = [wsamp[i] for i in order]
    cvi_vars = {}
    if cv is not None:
        sr, si = np.array(spec_res)[order], np.array(spec_int)[order]
        cvi_vars = {k: ("time", d[k].to_numpy(dtype=float), {"units": u, "long_name": ln}) for k, (u, ln) in CVI_OUT.items()}
        cvi_vars.update(
            dNdlogDp_res=(("time", "aerosol_diameter"), sr, {"units": "cm-3", "long_name": "in-cloud residual dN/dlogDp (CVI, EF-corrected)"}),
            dNdlogDp_int=(("time", "aerosol_diameter"), si, {"units": "cm-3", "long_name": "in-cloud interstitial dN/dlogDp (isokinetic)"}),
            CCN_res=(("time", "radius"), cumulative_above(sr, dnm, cut_nm, None), {"units": "cm-3", "long_name": "residual N(D > 2*radius)"}),
            CCN_int=(("time", "radius"), cumulative_above(np.nan_to_num(si), dnm, cut_nm, None), {"units": "cm-3", "long_name": "interstitial N(D > 2*radius)"}))
        CVIPairing.summary(d)
    nw = max([len(x) for x in wsamp] + [1])
    W = np.full((len(wsamp), nw), np.nan)
    for i, x in enumerate(wsamp):
        W[i, :len(x)] = x
    if met is not None:
        have_w = np.isfinite(d["sigma_w"]).sum()
        have_tp = (d["base_tp_source"] != "none").sum()
        have_ams = np.isfinite(d["ams_so4"]).sum()
        print(f"Met per pass: w in {have_w} (median sigma_w {np.nanmedian(d['sigma_w']):.2f} m s-1), "
              f"cloud-base T/p in {have_tp} ({(d['base_tp_source'] == 'base_band').sum()} from the base band), "
              f"AMS in {have_ams} of {len(d)} passes")
    print(f"Paired passes: {len(d)} on {t.normalize().nunique()} flights; median Nd {d.Nd.median():.0f}, "
          f"median N(>100 nm) {np.nanmedian(ccn[:, np.argmin(abs(cut_nm - 100))]):.0f} cm-3; "
          f"aerosol median {d.aer_dt_s.median() / 60:.1f} min and {d.aer_dist_km.median():.1f} km from the pass")

    ds = xr.Dataset(
        {"CDNC": ("time", d["Nd"].to_numpy(), {"units": "cm-3", "long_name": f"{a.nd_stat} in-cloud droplet number, {a.nd_dmin:g}-{a.nd_dmax:g} um, per cloud pass"}),
         "CCN": (("time", "radius"), ccn, {"units": "cm-3", "long_name": f"N(D > 2*radius), in-cloud {a.cvi_component} (CVI pairing)"
                                           if cv else f"N(D > 2*radius), {a.aer_stat} below-cloud size distribution"}),
         "cloud_frac": ("time", np.ones(len(d)), {"units": "1", "long_name": "every row is an in-cloud pass"}),
         "dNdlogDp": (("time", "aerosol_diameter"), pnsd, {"units": "cm-3", "long_name": f"in-cloud {a.cvi_component} dN/dlogDp (CVI pairing)"
                                                            if cv else f"{a.aer_stat} below-cloud dN/dlogDp"}),
         **cvi_vars,
         **{k: ("time", d[k].to_numpy(dtype=float)) for k in
            ["LWC", "alt", "lat", "lon", "cloud_base", "above_base", "duration_s", "n_s", "Nd_iqr_ratio",
             "n_aer_s", "aer_alt", "aer_dt_s", "aer_dist_km", "N_tot", "N_aitken_20_100", "N70_500"]},
         **({k: ("time", d[k].to_numpy(dtype=float), u) for k, u in MET_VARS.items()} if met is not None else {}),
         **({"base_tp_source": ("time", d["base_tp_source"].to_numpy(dtype=str)),
             "w": (("time", "w_sample"), W, {"units": "m s-1", "long_name": "1-Hz vertical wind during the pass"})}
            if met is not None else {})},
        coords={"time": t.values,
                "radius": ("radius", RADII_NM, {"units": "nm", "long_name": "cutoff radius"}),
                "diameter": ("radius", cut_nm, {"units": "nm", "long_name": "cutoff diameter"}),
                "aerosol_diameter": ("aerosol_diameter", dnm, {"units": "nm"})},
        attrs={"site": a.site_name, "cloud_dir": os.path.abspath(a.cloud_dir), "aerosol_dir": os.path.abspath(a.aerosol_dir),
               "settings": " ".join(f"{k}={v}" for k, v in vars(a).items() if k not in ("cloud_dir", "aerosol_dir", "out", "site_name")),
               "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "note": ("One row per near-base cloud pass; aerosol in cloud, same pass: CVI residuals / enhancement factor"
                        + (" + interstitial (isokinetic)" if a.cvi_component == "total" else "")
                        + (", LAS on the switched line (aircraft_cvi.ActivateCVIPairing)." if a.format == "activate" else ", raw FIMS (aircraft_cvi.py)."))
               if cv else "One row per near-base cloud pass; aerosol from clear-air isokinetic seconds below cloud base nearby."})
    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    ds.to_netcdf(a.out, encoding={v: {"zlib": True} for v in ds.data_vars})
    print(f"Wrote {a.out}. Run: python arm_ena_nd_pnsd.py quicklook {a.out} --min-cloud-frac 0.5")


if __name__ == "__main__":
    main()
