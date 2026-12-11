"""Readers for NASA ATom (DC-8, 2016-2018, four deployments), returning the same objects as
aircraft_build.read_cloud / read_aerosol so the below-cloud pairing runs unchanged.

Folder layout (data/aircraft/atom/):
    ATom_merge_V2_1925/MER-1HZ_DC8_ATom-<1..4>_V2.nc     1-Hz merge, one netCDF group per instrument:
        MMS            G_ALT (m), G_LAT, G_LONG
        Cloudindicator cloudindicator_CAPS: 0 clear, 1 aerosol-cloud transition, 2 liquid, 3 mixed phase, 4 cirrus
        NCoarseAerosol Ncoa1/2/3_CAPS: CAPS (CAS) number 1-10, 10-30, 30-50 um at STP; STP_Factor_CAPS (ambient -> STP)
    ATom_Aerosol_Properties_V2_2111/ATom_60s_aerosol_data.nc   merged AMP size distribution (NMASS, UHSAS, LAS,
        CAPS): dndlogd, 70 bins 2.7 nm - 50 um, dry, STP, 60-s records, with gps_altitude, lat/lon, ambient T and p

Droplets (the limitation of ATom): the public CAPS files give no per-bin droplet spectrum (the header says "See PI
for full size distributions"), only the size-range totals. In liquid cloud (cloudindicator 2) Nd is taken as
Ncoa1 + Ncoa2 + Ncoa3, i.e. 1-50 um (sizes for ammonium-sulfate optics), converted from STP to ambient with
STP_Factor_CAPS. --nd-dmin/--nd-dmax cannot be applied. There is no LWC: the LWC column is 1 in liquid cloud and
0 elsewhere, so the in-cloud test (Nd >= --min-nd and LWC >= --min-lwc) means "liquid cloud by the CAPS indicator
with Nd >= --min-nd".

Aerosol: each 60-s record is spread over the 60 seconds around its time stamp, so the 1-s logic of aircraft_build
(--min-aer seconds, distance and time windows) runs as for 1-Hz probes. A record is dropped when the CAPS cloud
indicator is 1-4 anywhere within 90 s of its stamp (the minute average would contain cloud). The droplet-number
mask of aircraft_build (--clear-nd) is not used for ATom: over the ocean the CAPS 1-50 um count holds coarse sea
salt in clear air. Values are converted from STP to ambient with the record's own T and p (--activate-stp keeps STP).
Records whose spectrum integrates to < 1 cm-3 are fill records (all bins 0) and are dropped.
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

_E1904 = pd.Timestamp("1904-01-01")
_E2016 = pd.Timestamp("2016-01-01")


def _var(nc, group, name):
    v = nc.groups[group].variables[name]
    v.set_auto_mask(True)
    x = np.ma.filled(v[:].astype(float), np.nan)
    x[x < -1000] = np.nan                                  # -9999 missing, -8888 below LLOD
    return x


def read_cloud_atom(merge_dir):
    """1-Hz CAPS Nd (cm-3, ambient, 1-50 um), LWC flag, cloud indicator and position from the ATom 1-Hz merges."""
    import netCDF4
    files = sorted(glob.glob(os.path.join(merge_dir, "MER-1HZ_DC8_ATom-*.nc")))
    if not files:
        sys.exit(f"No MER-1HZ_DC8_ATom-*.nc in {merge_dir}")
    parts = []
    for f in files:
        with netCDF4.Dataset(f) as nc:
            t = _E2016 + pd.to_timedelta(np.ma.filled(nc.variables["time"][:].astype(float), np.nan), unit="s")
            ci = _var(nc, "Cloudindicator", "cloudindicator_CAPS")
            n1, n2, n3 = (_var(nc, "NCoarseAerosol", f"Ncoa{k}_CAPS") for k in (1, 2, 3))
            stp = _var(nc, "NCoarseAerosol", "STP_Factor_CAPS")
            alt, lat, lon = _var(nc, "MMS", "G_ALT"), _var(nc, "MMS", "G_LAT"), _var(nc, "MMS", "G_LONG")
        nd = (n1 + np.nan_to_num(n2) + np.nan_to_num(n3)) / np.where(stp > 0, stp, np.nan)
        lwc = np.where(np.isfinite(ci), (ci == 2).astype(float), np.nan)
        df = pd.DataFrame({"Nd": nd, "LWC": lwc, "cflag": ci, "alt": alt, "lat": lat, "lon": lon},
                          index=pd.DatetimeIndex(t).floor("s"))
        df = df[df.index.notna()]
        liq, clr = df.cflag == 2, df.cflag == 0
        print(f"  {os.path.basename(f)}: {len(df)} s, {df.index.normalize().nunique()} days; CAPS indicator "
              f"{df.cflag.notna().mean():.0%} of seconds; liquid cloud {int(liq.sum())} s (median Nd {df.Nd[liq].median():.0f}, "
              f"Nd >= 10: {int((liq & (df.Nd >= 10)).sum())} s); clear-air 1-50 um count p50/p90 "
              f"{df.Nd[clr].quantile(.5):.2f}/{df.Nd[clr].quantile(.9):.2f} cm-3")
        parts.append(df)
    c = pd.concat(parts).sort_index()
    c = c[~c.index.duplicated()]
    print("CAPS: Nd = Ncoa1+Ncoa2+Ncoa3 (1-50 um, ambient) in liquid cloud (indicator 2); no per-bin spectrum, "
          "--nd-dmin/--nd-dmax not applied; LWC column = liquid-cloud flag")
    return c


def read_aerosol_atom(aerosol_dir, cloud=None, stp=False, max_alt=5000.0, pad_s=90):
    """Merged AMP dN/dlogDp (cm-3) spread to 1 s from the 60-s records, plus position; grid in nm."""
    import xarray as xr
    f = os.path.join(aerosol_dir, "ATom_60s_aerosol_data.nc")
    if not os.path.exists(f):
        sys.exit(f"No ATom_60s_aerosol_data.nc in {aerosol_dir}")
    with xr.open_dataset(f, decode_times=False) as ds:
        t = _E1904 + pd.to_timedelta(ds.DateTime_UTC.values.astype(float), unit="s")
        X = np.array(ds.dndlogd.values, dtype=float, copy=True)
        dnm = ds.Diameter.values.astype(float) * 1000.0
        alt, lat, lon = (np.array(ds[v].values, dtype=float) for v in ("gps_altitude", "latitude", "longitude"))
        P, T = np.array(ds.ambient_pressure.values, dtype=float), np.array(ds.ambient_temperature.values, dtype=float)
    X[X < 0] = np.nan
    sec = (pd.DatetimeIndex(t).second.to_numpy())
    print(f"Aerosol: ATom 60-s merged AMP spectrum, {len(dnm)} bins {dnm[0]:.1f} nm - {dnm[-1] / 1000:.0f} um, dry; "
          f"{len(t)} records, {np.isfinite(X).any(axis=1).sum()} with a spectrum; time stamps on the full minute "
          f"{np.mean(sec == 0):.0%} (taken as the record centre, +/- 30 s)")
    ntot = np.nansum(X * np.gradient(np.log10(dnm))[None, :], axis=1)
    empty = np.isfinite(X).any(axis=1) & ~(ntot >= 1.0)      # all-zero spectra (fill records, e.g. 1 Oct 2017)
    print(f"  {int(empty.sum())} records with a spectrum totalling < 1 cm-3 (all zeros) dropped")
    keep = np.isfinite(X).any(axis=1) & ~empty & (alt < max_alt)
    if not stp:
        f_amb = (P / 1013.25) * (273.15 / T)
        bad = ~np.isfinite(f_amb)
        keep &= ~bad
        X = X * f_amb[:, None]
    n0 = int(keep.sum())
    if cloud is not None and "cflag" in cloud:
        cs = cloud["cflag"]
        wet = cs[cs >= 1].index
        ws = pd.Series(1.0, index=wet).reindex(pd.date_range(cs.index.min(), cs.index.max(), freq="1s"), fill_value=0.0)
        ws = ws.rolling(2 * pad_s + 1, center=True, min_periods=1).max()
        hit = ws.reindex(pd.DatetimeIndex(t).floor("s")).fillna(0).to_numpy() > 0
        keep &= ~hit
        print(f"  CAPS cloud indicator 1-4 within {pad_s} s removes {n0 - int(keep.sum())} of {n0} records below {max_alt:.0f} m")
    idx = np.where(keep)[0]
    off = np.arange(-30, 30)
    tt = (pd.DatetimeIndex(t[idx]).floor("s").values[:, None] + off[None, :].astype("timedelta64[s]")).ravel()
    rows = np.repeat(idx, len(off))
    a = pd.DataFrame(X[rows], index=pd.DatetimeIndex(tt))
    m = pd.DataFrame({"alt": alt[rows], "lat": lat[rows], "lon": lon[rows]}, index=a.index)
    k = ~a.index.duplicated()
    a, m = a[k].sort_index(), m[k].sort_index()
    print(f"  {len(idx)} clear-air records below {max_alt:.0f} m -> {len(a)} s; "
          f"{'STP' if stp else 'converted from STP to ambient with each record T and p'}")
    return a, m, dnm
