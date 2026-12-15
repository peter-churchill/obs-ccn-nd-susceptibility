"""Readers for RACORO (ARM AAF, CIRPAS Twin Otter, SGP, 22 Jan - 30 Jun 2009), returning the same objects as
aircraft_build.read_cloud / read_aerosol so the below-cloud pairing runs unchanged.

Folder layout (data/aircraft/racoro/, from racoro_get.sh):
    comstock-merged/racoro.YYYYMMDD.HHMMSS.cdf  1 Hz per flight: base_time + time_offset (epoch s), lat, lon (degrees
                                                WEST, positive -> negated here), gps_alt (m MSL), lwc_gerber (PVM,
                                                g m-3), drop_conc_cas (0.5-50 um total), aer_conc_pcasp (total)
    jonsson-cas/CASF_10hz_YYYYMMDD.TXT          10 Hz, no header: decimal UTC hours, then 20 channels, "particle
                                                concentration per channel per 0.1 second" (README_CASF.doc)
    jonsson-pcasp/PCASP_YYMMDDNN.txt            1 Hz, comma separated, no header: field 1 elapsed s, 2-21 channels
                                                (concentration per channel), ..., field 39 UTC hh:mm:ss;
                                                pcasp_bounds.txt gives the 20 bins (0.100-2.243 um)

Droplets: CAS bin edges from the channel-diameter table of README_CASF.doc (0.58-50.1 um, sized for water; the table
reads in LibreOffice, `strings` misses part of it). Nd = sum over --nd-dmin/--nd-dmax (fraction of each bin inside, in
log D), averaged from 10 Hz to 1 s. LWC is the Gerber PVM; the LWC from the CAS bins is printed against it as a check.
Aerosol: PCASP (--racoro-aerosol pcasp, default) per-bin concentrations -> dN/dlogDp, as stored (the files do not
say STP or ambient; the sum of the bins is compared with the merged aer_conc_pcasp and printed), or the Collins DMA
(--racoro-aerosol dma, --aerosol-dir .../collins-dma, ~12 nm up, ~70-s scans; see read_dma_racoro).
"""
import glob
import os
import re
import sys

import numpy as np
import pandas as pd


def read_merged(merged_dir):
    import xarray as xr
    parts = []
    for f in sorted(glob.glob(os.path.join(merged_dir, "racoro.2009*.cdf"))):
        with xr.open_dataset(f, decode_times=False) as d:
            t = pd.to_datetime(float(d.base_time.values) + d.time_offset.values.astype(float), unit="s")
            g = lambda v: np.where(d[v].values.astype(float) < -9000, np.nan, d[v].values.astype(float))   # noqa: E731
            parts.append(pd.DataFrame({"lat": g("lat"), "lon": -g("lon"), "alt": g("gps_alt"), "LWC": g("lwc_gerber"),
                                       "Nd_cas_merged": g("drop_conc_cas"), "pcasp_merged": g("aer_conc_pcasp"),
                                       "cpc10_merged": g("aer_conc_cpc1")},
                                      index=pd.DatetimeIndex(t).floor("s")))
    if not parts:
        sys.exit(f"No racoro.2009*.cdf in {merged_dir}")
    m = pd.concat(parts).sort_index()
    return m[~m.index.duplicated()]


def _merged_dir(d):
    return os.path.join(os.path.dirname(os.path.normpath(d)), "comstock-merged")


# README_CASF.doc channel-diameter table (um): lower, upper edges of channels 1-20
CAS_LO = np.array([0.58, 0.62, 0.67, 0.74, 0.81, 0.90, 1.00, 1.20, 1.45, 1.78, 2.30, 2.95, 3.94, 6.32, 8.89, 11.6, 15.7, 20.2, 26.7, 34.3])
CAS_UP = np.array([0.62, 0.67, 0.74, 0.81, 0.90, 1.00, 1.20, 1.45, 1.78, 2.30, 2.95, 3.94, 6.32, 8.89, 11.6, 15.7, 20.2, 26.7, 34.3, 50.1])


def read_cloud_racoro(cas_dir, dmin=2.0, dmax=50.0, merged_dir=None):
    """1-Hz CAS droplet number over dmin-dmax um (cm-3), PVM LWC and position from the merged files."""
    w = np.clip((np.log10(np.minimum(CAS_UP, dmax)) - np.log10(np.maximum(CAS_LO, dmin))) / np.log10(CAS_UP / CAS_LO), 0, 1)
    vol = w * (np.pi / 6) * (np.sqrt(CAS_LO * CAS_UP) * 1e-4) ** 3 * 1e6          # g m-3 per (cm-3 in the bin)
    mer = read_merged(merged_dir or _merged_dir(cas_dir))
    parts = []
    for f in sorted(glob.glob(os.path.join(cas_dir, "CASF_10hz_2009*.TXT"))):
        day = pd.Timestamp(re.search(r"(2009\d{4})", os.path.basename(f)).group(1))
        X = pd.read_csv(f, sep=r"[,\s]+", header=None, engine="python", on_bad_lines="skip").apply(pd.to_numeric, errors="coerce")
        if X.shape[1] < 21:
            print(f"  {os.path.basename(f)}: {X.shape[1]} columns, skipped")
            continue
        h = X.iloc[:, 0].to_numpy(float)
        B = np.array(X.iloc[:, 1:21].to_numpy(float), copy=True)
        B[B < 0] = np.nan
        t = day + pd.to_timedelta(h, unit="h")
        nd = np.nansum(B * w[None, :], axis=1)
        lw = np.nansum(B * vol[None, :], axis=1)
        bad = ~np.isfinite(B).any(axis=1)
        nd[bad] = np.nan; lw[bad] = np.nan
        s = pd.DataFrame({"Nd": nd, "LWC_cas": lw}, index=pd.DatetimeIndex(t)).dropna()
        parts.append(s.resample("1s").mean().dropna())
    if not parts:
        sys.exit(f"No CASF_10hz_2009*.TXT in {cas_dir}")
    nd = pd.concat(parts).sort_index()
    nd = nd[~nd.index.duplicated()]
    c = nd.join(mer[["LWC", "alt", "lat", "lon", "Nd_cas_merged"]], how="inner")
    ic = (c.Nd >= 10) & (c.LWC >= 0.05)
    r = (c.Nd / c.Nd_cas_merged)[ic & (c.Nd_cas_merged > 10)]
    rl = (c.LWC_cas / c.LWC)[ic & (c.LWC > 0.05)]
    med = lambda x: np.median(x) if len(x) else np.nan   # noqa: E731
    print(f"Cloud probe: RACORO CAS {dmin:g}-{dmax:g} um (README table edges), 10 Hz -> 1 s, as stored; LWC = Gerber PVM; "
          f"{len(c)} s on {c.index.normalize().nunique()} flights, in cloud (Nd >= 10, LWC >= 0.05) {int(ic.sum())} s, "
          f"median Nd {c.Nd[ic].median():.0f} cm-3; in cloud: Nd / merged drop_conc_cas (0.5-50 um) median {med(r):.2f}, "
          f"LWC from CAS bins / PVM median {med(rl):.2f}")
    return c.drop(columns=["Nd_cas_merged", "LWC_cas"])


def _pcasp_bounds(pcasp_dir):
    rows = [l.split(",") for l in open(os.path.join(pcasp_dir, "pcasp_bounds.txt")).read().splitlines()[1:] if l.strip()]
    b = np.array([[float(x) for x in r[1:4]] for r in rows])
    return b[:, 0], b[:, 1], b[:, 2]


_MON = {m: i for i, m in enumerate(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul"], 1)}
_NUM = re.compile(r"-?\d+\.\d{5}")          # every DMA value has 5 decimals; columns can run together without a tab


def _wet_seconds(cloud, clear_nd, pad_s):
    if cloud is None or clear_nd <= 0:
        return None
    wet = cloud.index[cloud["Nd"] >= clear_nd]
    if not len(wet):
        return None
    ws = pd.Series(1.0, index=wet).reindex(pd.date_range(cloud.index.min(), cloud.index.max(), freq="1s"), fill_value=0.0)
    return ws.rolling(2 * pad_s + 1, center=True, min_periods=1).max() > 0


def read_dma_racoro(dma_dir, mer, cloud=None, clear_nd=1.0, pad_s=2):
    """Collins (Texas A&M) DMA, one 'DMA orig bins t <ddMonyy>.txt' per day folder: line 1 = diameters (um), then
    hh:mm:ss + one value per diameter per scan. Units decided against the merged CPC (> 10 nm): the integral over the
    scan as dN/dlogDp vs as per-bin values. Scans are spread to the next scan start (at most 120 s); a scan touching
    cloud (Nd >= clear_nd, +/- pad_s) or totalling < 1 cm-3 is dropped."""
    ws = _wet_seconds(cloud, clear_nd, pad_s)
    scans, grid = [], None
    for f in sorted(glob.glob(os.path.join(dma_dir, "*", "*orig bins*.txt"))):
        fol = os.path.basename(os.path.dirname(f))
        mm = re.match(r"([A-Z][a-z]{2})(\d{1,2})$", fol)
        if not mm or mm.group(1) not in _MON:
            print(f"  DMA: folder {fol} not a date, skipped"); continue
        day = pd.Timestamp(2009, _MON[mm.group(1)], int(mm.group(2)))
        lines = open(f, errors="replace").read().splitlines()
        d = np.array([float(x) for x in _NUM.findall(lines[0])]) * 1000.0      # nm
        if grid is None:
            grid = d
        elif len(d) != len(grid) or not np.allclose(d, grid, rtol=0.01):
            print(f"  DMA {fol}: different diameter grid ({len(d)} bins), skipped"); continue
        for l in lines[1:]:
            tm = re.match(r"\s*(\d{1,2}:\d{2}:\d{2})", l)
            if not tm:
                continue
            v = np.array([float(x) for x in _NUM.findall(l[tm.end():])])
            if len(v) != len(grid):
                continue
            scans.append((day + pd.to_timedelta(tm.group(1)), v))
    if not scans:
        sys.exit(f"No readable 'DMA orig bins' files under {dma_dir}")
    scans.sort(key=lambda x: x[0])
    T = pd.DatetimeIndex([x[0] for x in scans]); V = np.array([x[1] for x in scans]); V[V < 0] = np.nan
    dlog = np.gradient(np.log10(grid))
    cpc = mer["cpc10_merged"].reindex(T, method="nearest", tolerance=pd.Timedelta("40s")).to_numpy()
    k = np.isfinite(cpc) & (cpc > 50)
    r_dlog = np.nanmedian(np.nansum(V[k] * dlog[None, :], axis=1) / cpc[k]) if k.any() else np.nan
    r_bin = np.nanmedian(np.nansum(V[k], axis=1) / cpc[k]) if k.any() else np.nan
    as_dlog = not (abs(np.log(r_bin)) < abs(np.log(r_dlog))) if np.isfinite(r_dlog) and np.isfinite(r_bin) else True
    X = V if as_dlog else V / dlog[None, :]
    print(f"Aerosol: RACORO Collins DMA, {len(grid)} bins {grid[0]:.1f}-{grid[-1]:.0f} nm, {len(T)} scans on {T.normalize().nunique()} days; "
          f"vs merged CPC (> 10 nm): integral as dN/dlogDp {r_dlog:.2f}, sum as per-bin {r_bin:.2f} -> read as "
          f"{'dN/dlogDp' if as_dlog else 'per-bin'} (n={int(k.sum())}); values as stored (STP/ambient not stated)")
    gap = pd.Series(T).diff().shift(-1).dt.total_seconds().fillna(70).clip(upper=120).to_numpy()
    tt, rows, kept = [], [], 0
    for i in range(len(T)):
        tot = np.nansum(X[i] * dlog)
        if not np.isfinite(X[i]).any() or tot < 1:
            continue
        secs = pd.date_range(T[i].floor("s"), periods=max(int(gap[i]), 1), freq="1s")
        if ws is not None and ws.reindex(secs).fillna(False).to_numpy(bool).any():
            continue
        tt.append(secs.values); rows += [i] * len(secs); kept += 1
    a = pd.DataFrame(X[rows], index=pd.DatetimeIndex(np.concatenate(tt)))
    a = a[~a.index.duplicated()].sort_index()
    print(f"  {kept} clear-air scans (median spacing {np.median(gap):.0f} s) -> {len(a)} s")
    m = mer.reindex(a.index)[["alt", "lat", "lon"]]
    ok = m["alt"].notna().to_numpy()
    return a[ok], m[ok], grid


def read_aerosol_racoro(pcasp_dir, merged_dir=None, cloud=None, clear_nd=1.0, pad_s=2, which="pcasp"):
    """1-Hz PCASP (or, with which='dma', the Collins DMA) dN/dlogDp (cm-3, as stored) in clear air, plus position; grid in nm."""
    mer = read_merged(merged_dir or _merged_dir(pcasp_dir))
    if which == "dma":
        return read_dma_racoro(pcasp_dir, mer, cloud=cloud, clear_nd=clear_nd, pad_s=pad_s)
    lo, up, gm = _pcasp_bounds(pcasp_dir)
    dlog = np.log10(up / lo)
    parts = []
    for f in sorted(glob.glob(os.path.join(pcasp_dir, "PCASP_09*.txt"))):
        mm = re.search(r"PCASP_(\d{6})", os.path.basename(f))
        day = pd.to_datetime("20" + mm.group(1), format="%Y%m%d")
        D = pd.read_csv(f, header=None, skipinitialspace=True, on_bad_lines="skip", engine="python")
        if D.shape[1] < 39:
            print(f"  {os.path.basename(f)}: {D.shape[1]} fields, skipped")
            continue
        clk = D.iloc[:, 38].astype(str).str.strip()
        t = day + pd.to_timedelta(clk, errors="coerce")
        back = t.diff().dt.total_seconds() < -43200                    # flights past midnight UTC
        if back.any():
            t = t + pd.to_timedelta(back.cumsum().clip(upper=1) * 86400, unit="s")
        X = np.array(D.iloc[:, 1:21].apply(pd.to_numeric, errors="coerce").to_numpy(float), copy=True)
        X[X < 0] = np.nan
        ok = t.notna().to_numpy()
        parts.append(pd.DataFrame(X[ok] / dlog[None, :], index=pd.DatetimeIndex(t[ok]).floor("s")))
    a = pd.concat(parts).sort_index()
    a = a[~a.index.duplicated()]
    tot = (a.to_numpy() * dlog[None, :]).sum(axis=1)
    pm = mer["pcasp_merged"].reindex(a.index).to_numpy()
    k = np.isfinite(tot) & np.isfinite(pm) & (pm > 20)
    print(f"Aerosol: RACORO PCASP, {len(gm)} bins {lo[0] * 1000:.0f}-{up[-1] * 1000:.0f} nm, per-bin concentration -> dN/dlogDp, "
          f"as stored; {len(a)} s on {a.index.normalize().nunique()} flights; sum of bins / merged aer_conc_pcasp median "
          f"{np.median(tot[k] / pm[k]) if k.any() else np.nan:.2f} (n={int(k.sum())})")
    if cloud is not None and clear_nd > 0:
        wet = cloud.index[cloud["Nd"] >= clear_nd]
        if len(wet):
            ws = pd.Series(1.0, index=wet).reindex(pd.date_range(cloud.index.min(), cloud.index.max(), freq="1s"), fill_value=0.0)
            ws = ws.rolling(2 * pad_s + 1, center=True, min_periods=1).max()
            hit = ws.reindex(a.index).fillna(0).to_numpy() > 0
            print(f"  droplet-probe cloud mask (Nd >= {clear_nd} cm-3, +/- {pad_s} s) removes {hit.mean():.0%} of aerosol seconds")
            a = a[~hit]
    m = mer.reindex(a.index)[["alt", "lat", "lon"]]
    ok = m["alt"].notna().to_numpy() & np.isfinite(a.to_numpy()).any(axis=1)
    return a[ok], m[ok], gm * 1000.0
