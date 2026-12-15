"""Readers for the harmonized CIRPAS Twin Otter marine stratocumulus data set (Sorooshian et al. 2018, Sci. Data 5,
180026; figshare 10.6084/m9.figshare.5099983 v11), returning the same objects as aircraft_build.read_cloud /
read_aerosol so the below-cloud pairing runs unchanged. One campaign per build (bin bounds change between missions).

Folder layout (data/aircraft/cirpas/<campaign>/, from cirpas_get.sh): one CSV per instrument with all flights,
<campaign>_<instrument>_V5.csv. Probe and SMPS files keep the bin bounds in their first three columns
(Dp_LowerBound, Dp_UpperBound, Dp_GeoMean; um for probes, nm for the SMPS) on the first n rows, then an empty
column, RF, UTC (MM/DD/YYYY HH:MM:SS) and the channels.

    Cabin   1 Hz: Lat, Lon, Alt_CMIGITS_m, T (K), P_mb, LWC (PVM-100A, g m-3), ambient
    CDP     1 Hz, 30 channels ~2-50 um       } counts per cm3 per bin (ReadMe: "not dN/dlog(Dp)")
    CASF    1 Hz, 20 channels ~0.6-50 um     }   droplet number summed over --nd-dmin/--nd-dmax (fraction of each
    FSSP    1 Hz, 20 channels ~2-45 um       }   bin inside, in log D); --cirpas-cloud-probe auto: CDP > CASF > FSSP
    PCASP   1 Hz, 20 channels ~0.11-2.6 um   counts per cm3 per bin -> dN/dlogDp
    SMPS    dN/dlogDp, one row per scan start (~110 s), 85 bins (MASE I/II) or 106 (E-PEACE, NiCE, BOAS); none later
    CVI/CV  start and end of the periods when instruments sampled behind the CVI (or the reverse inlet, MASE II)

Aerosol: --cirpas-aerosol smps (default where the campaign has one) or pcasp. SMPS scans are spread over the
seconds to the next scan start (at most 300 s); a scan is dropped when any second of it is in cloud (CAS/CDP Nd >=
--clear-nd) or inside a CVI / reverse-inlet period. SMPS quality: the inversion's fill template in the smallest bins
(a value repeated in many scans) is set missing and bins finite in < 90 % of scans dropped; scans whose integral is
more than 2x the cabin CPC (> 10 nm) are dropped. PCASP seconds are screened the same way, second by second.
Units: the ReadMe does not say STP or ambient for the probes or the SMPS; values are used as stored (stated).
"""
import glob
import os
import re
import sys

import numpy as np
import pandas as pd


def _find(folder, inst):
    f = sorted(glob.glob(os.path.join(folder, f"*_{inst}_V*.csv")))
    return f[0] if f else None


def _utc(col):
    s = col.astype(str).str.strip()
    t = pd.to_datetime(s, format="%m/%d/%Y %H:%M:%S", errors="coerce")
    bad = t.isna() & s.str.contains(r"\.", regex=True)
    if bad.any():
        t[bad] = pd.to_datetime(s[bad], format="%m/%d/%Y %H:%M:%S.%f", errors="coerce")
    return t


def _table(path, chan_pat):
    """-> (times, flight ids, channel array, lower, upper, geomean) for one instrument CSV."""
    d = pd.read_csv(path, low_memory=False)
    ch = [c for c in d.columns if re.search(chan_pat, c, re.I)]
    if not ch:
        sys.exit(f"{path}: no channel columns matching {chan_pat}: {list(d.columns)[:10]}")
    n = len(ch)
    lo = pd.to_numeric(d.iloc[:n, 0], errors="coerce").to_numpy(float)
    up = pd.to_numeric(d.iloc[:n, 1], errors="coerce").to_numpy(float)
    gm = pd.to_numeric(d.iloc[:n, 2], errors="coerce").to_numpy(float)
    t = _utc(d["UTC"])
    X = np.array(d[ch].apply(pd.to_numeric, errors="coerce").to_numpy(float), copy=True)
    X[X < 0] = np.nan
    ok = t.notna().to_numpy()
    return pd.DatetimeIndex(t[ok]), d["RF"].astype(str).to_numpy()[ok], X[ok], lo, up, gm


def read_cabin(folder):
    f = _find(folder, "Cabin")
    if f is None:
        sys.exit(f"No *_Cabin_V*.csv in {folder}")
    d = pd.read_csv(f, low_memory=False)
    t = _utc(d["UTC"])
    num = lambda c: pd.to_numeric(d[c], errors="coerce").to_numpy(float) if c in d else np.full(len(d), np.nan)   # noqa: E731
    cab = pd.DataFrame({"alt": num("Alt_CMIGITS_m"), "lat": num("Lat"), "lon": num("Lon"), "LWC": num("LWC"),
                        "T": num("T"), "P": num("P_mb"), "w": num("WindVerSpeed"), "cpc": num("Na_CPC"),
                        "RF": d["RF"].astype(str).to_numpy()},
                       index=pd.DatetimeIndex(t).floor("s"))
    cab = cab[cab.index.notna()]
    return cab[~cab.index.duplicated()].sort_index()


def read_cloud_cirpas(folder, dmin, dmax, probe="auto"):
    """1-Hz droplet number (cm-3) over dmin-dmax um from CDP / CASF / FSSP, LWC from the PVM (else from the droplet bins), position from Cabin."""
    order = {"auto": ["CDP", "CASF", "FSSP"], "cdp": ["CDP"], "casf": ["CASF"], "fssp": ["FSSP"]}[probe]
    cab = read_cabin(folder)
    for inst in order:
        f = _find(folder, inst)
        if f is None:
            continue
        t, rf, X, lo, up, gm = _table(f, rf"^{inst}_ch\d+$")
        if np.isfinite(X).any(axis=1).mean() < 0.05:
            print(f"  {inst}: almost no data in {os.path.basename(f)}, trying the next probe")
            continue
        dlog = np.log10(up / lo)
        w = np.clip((np.log10(np.minimum(up, dmax)) - np.log10(np.maximum(lo, dmin))) / dlog, 0, 1)
        nd = np.nansum(X * w[None, :], axis=1)
        nd[~np.isfinite(X).any(axis=1)] = np.nan
        dc = gm * 1e-4                                                        # cm
        lwc_b = np.nansum(X * w[None, :] * (np.pi / 6) * dc[None, :] ** 3, axis=1) * 1e6   # g m-3 from the bins
        lwc_b[~np.isfinite(X).any(axis=1)] = np.nan
        c = pd.DataFrame({"Nd": nd, "LWC_bins": lwc_b}, index=t.floor("s"))
        c = c[~c.index.duplicated()].join(cab[["LWC", "alt", "lat", "lon"]], how="inner")
        src = "PVM"
        if c.LWC.notna().mean() < 0.05:                                       # NiCE: no PVM in the Cabin file
            c["LWC"] = c.LWC_bins
            src = f"{inst} bins (no PVM LWC in this campaign)"
        else:
            both = c.LWC.notna() & (c.LWC_bins > 0.05) & (c.LWC > 0.05)
            if both.sum() > 100:
                print(f"  LWC {inst} bins / PVM in cloud: median {np.median(c.LWC_bins[both] / c.LWC[both]):.2f}")
        c = c.drop(columns="LWC_bins")
        ic = (c.Nd >= 10) & (c.LWC >= 0.05)
        print(f"Cloud probe: {os.path.basename(folder)} {inst} ({len(lo)} bins {lo[0]:.2f}-{up[-1]:.1f} um, counts per bin; "
              f"Nd over {dmin:g}-{dmax:g} um, as stored), LWC = {src}; {len(c)} s on {pd.Series(rf).nunique()} flights, "
              f"in cloud (Nd >= 10, LWC >= 0.05) {int(ic.sum())} s, median Nd {c.Nd[ic].median():.0f} cm-3")
        return c
    sys.exit(f"No usable droplet probe ({'/'.join(order)}) in {folder}")


def _cvi_periods(folder):
    f = sorted(glob.glob(os.path.join(folder, "*_CV*_V*.csv")))
    if not f:
        return []
    d = pd.read_csv(f[0], low_memory=False)
    cols = [c for c in d.columns if re.search(r"start|end|stop", c, re.I)]
    out = []
    for cs in [c for c in cols if re.search("start", c, re.I)]:
        key = re.sub(r"(?i)start", "", cs)
        ce = next((c for c in cols if c != cs and re.sub(r"(?i)end|stop", "", c) == key), None)
        if ce is None:
            continue
        a, b = _utc(d[cs]), _utc(d[ce])
        out += [(x, y) for x, y in zip(a, b) if pd.notna(x) and pd.notna(y) and y >= x]
    print(f"  {os.path.basename(f[0])}: {len(out)} CVI / reverse-inlet periods (columns {cols})")
    return out


class _Mask:
    """Seconds in cloud (Nd >= clear_nd, +/- pad_s) or inside a CVI / reverse-inlet period; built once, queried per scan."""
    def __init__(self, cloud, clear_nd, pad_s, periods):
        self.ws, self.periods = None, periods
        if cloud is not None and clear_nd > 0:
            wet = cloud.index[cloud["Nd"] >= clear_nd]
            if len(wet):
                ws = pd.Series(1.0, index=wet).reindex(pd.date_range(cloud.index.min(), cloud.index.max(), freq="1s"), fill_value=0.0)
                self.ws = ws.rolling(2 * pad_s + 1, center=True, min_periods=1).max() > 0
        self.pa = np.array([p[0] for p in periods], dtype="datetime64[ns]")
        self.pb = np.array([p[1] for p in periods], dtype="datetime64[ns]")

    def __call__(self, index):
        bad = np.zeros(len(index), bool)
        if self.ws is not None:
            bad |= self.ws.reindex(index).fillna(False).to_numpy(bool)
        if len(self.pa):
            v = index.values
            k = np.searchsorted(self.pa, v, side="right") - 1
            bad |= (k >= 0) & (v <= self.pb[np.clip(k, 0, None)])
        return bad


def read_aerosol_cirpas(folder, cloud=None, clear_nd=1.0, pad_s=2, which="auto"):
    """dN/dlogDp (cm-3, as stored) at 1 s from the SMPS (scans spread) or the PCASP, plus position; grid in nm."""
    cab = read_cabin(folder)
    mask = _Mask(cloud, clear_nd, pad_s, sorted(_cvi_periods(folder)))
    smps = _find(folder, "SMPS")
    if which == "auto":
        which = "smps" if smps else "pcasp"
    if which == "smps":
        if smps is None:
            sys.exit(f"No SMPS file in {folder} (the SMPS flew on MASE I/II, E-PEACE, NiCE, BOAS); use --cirpas-aerosol pcasp")
        t, rf, X, lo, up, gm = _table(smps, r"^NumDist\d+$")
        grid = gm.astype(float)
        # 1) fill template: bins the inversion could not fill repeat one value in many scans (BOAS 0.5, 0.63, ...;
        #    E-PEACE 11.38, 10.26, ...; MASE I 0 / 3.4 below 19 nm). A value equal to its bin's mode, where that mode
        #    occurs in > 10 % of scans, or a near-constant floor (most scans within 5 % of the bin median), is set
        #    missing (bins < 60 nm only); bins then finite in < 90 % of scans are dropped.
        nfill = 0
        for j in np.where(grid < 60)[0]:                      # template sits in the small bins; zeros above are real low counts
            col = np.round(X[:, j], 3)
            fin = np.isfinite(col)
            v = pd.Series(col[fin]).value_counts()
            if len(v) and v.iloc[0] > 0.10 * fin.sum():
                hit = col == v.index[0]
                X[hit, j] = np.nan; nfill += int(hit.sum())
            # near-constant floor (MASE I: 3.42, 3.43, 3.53 ... below 19 nm): most scans within 5 % of the bin median
            col = X[:, j]; fin = np.isfinite(col)
            if fin.sum() > 20:
                med = np.median(col[fin])
                near = fin & (np.abs(col - med) <= 0.05 * max(med, 1e-9))
                if near.sum() > 0.5 * fin.sum():
                    X[near, j] = np.nan; nfill += int(near.sum())
        # 3) floor step: adjacent bins differ by ~3-6 % in size, so a rise of > 10x in the median spectrum within three
        #    bins below 60 nm marks the edge of an inversion floor (MASE I: ~3.4 cm-3 up to 19 nm); the
        #    bins below that edge are dropped.
        import warnings
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore", RuntimeWarning)
            M = np.nanmedian(np.where(X > 0, X, np.nan), axis=0)
            nb = len(M)
            ahead = np.array([np.nanmax(M[j + 1:min(j + 4, nb)]) if j + 1 < nb and np.isfinite(M[j + 1:min(j + 4, nb)]).any()
                              else np.nan for j in range(nb)])          # largest median within the next 3 bins
            step = np.where((grid < 60) & np.isfinite(M) & np.isfinite(ahead) & (ahead > 10 * M))[0]
        if len(step):
            j = step[-1]
            X[:, :j + 1] = np.nan
            print(f"  SMPS floor step: median spectrum rises {ahead[j] / M[j]:.0f}x within 3 bins above {grid[j]:.1f} nm; "
                  f"bins up to {grid[j]:.1f} nm dropped")
        have = np.isfinite(X).any(axis=1)
        keepb = np.isfinite(X[have]).mean(axis=0) >= 0.9
        if not keepb.all():
            print(f"  SMPS fill template: {nfill} values set missing; {int((~keepb).sum())} bins dropped "
                  f"(kept {grid[keepb][0]:.1f}-{grid[keepb][-1]:.0f} nm)")
        X, lo, up, grid = X[:, keepb], lo[keepb], up[keepb], grid[keepb]
        # 2) scan check against the cabin CPC (> 10 nm, 60-s mean): an SMPS integral above 2x the CPC is a broken scan
        #    (the SMPS cannot see more than the CPC); low ratios are kept (new particles below the SMPS range).
        cpc = cab["cpc"].rolling("60s").mean().reindex(t.floor("s"), method="nearest", tolerance=pd.Timedelta("60s")).to_numpy()
        integ = np.nansum(X * np.log10(up / lo)[None, :], axis=1)
        ratio = integ / cpc
        badq = np.isfinite(ratio) & (cpc > 50) & (ratio > 2.0)
        X[badq] = np.nan
        rr = ratio[np.isfinite(ratio) & (cpc > 50)]
        print(f"  SMPS integral / cabin CPC (> 10 nm): median {np.median(rr) if len(rr) else np.nan:.2f}; "
              f"{int(badq.sum())} scans above 2x dropped")
        st = pd.Series(t).sort_values()
        dur = (st.shift(-1) - st).dt.total_seconds().fillna(110).clip(upper=300).to_numpy()
        order = st.index.to_numpy()
        tt, rows, kept = [], [], 0
        for k, d in zip(order, dur):
            secs = pd.date_range(t[k].floor("s"), periods=max(int(d), 1), freq="1s")
            if not np.isfinite(X[k]).any() or mask(secs).any():
                continue
            tt.append(secs); rows += [k] * len(secs); kept += 1
        idx = pd.DatetimeIndex(np.concatenate([s.values for s in tt])) if tt else pd.DatetimeIndex([])
        a = pd.DataFrame(X[rows], index=idx)
        print(f"Aerosol: {os.path.basename(folder)} SMPS, {len(grid)} bins {grid[0]:.1f}-{grid[-1]:.0f} nm, dN/dlogDp as stored; "
              f"{len(t)} scans (median {np.median(dur):.0f} s), {kept} clear-air scans outside the CVI periods -> {len(a)} s")
    else:
        f = _find(folder, "PCASP")
        if f is None:
            sys.exit(f"No PCASP file in {folder}")
        t, rf, X, lo, up, gm = _table(f, r"^PCASP_ch\d+$")
        grid = gm * 1000.0
        a = pd.DataFrame(X / np.log10(up / lo)[None, :], index=t.floor("s"))
        a = a[~a.index.duplicated()]
        bad = mask(a.index) | ~np.isfinite(a.to_numpy()).any(axis=1)
        print(f"Aerosol: {os.path.basename(folder)} PCASP, {len(grid)} bins {lo[0] * 1000:.0f}-{up[-1] * 1000:.0f} nm, counts per bin "
              f"-> dN/dlogDp, as stored; {len(a)} s, {int(bad.sum())} in cloud / CVI / empty dropped")
        a = a[~bad]
    a = a[~a.index.duplicated()].sort_index()
    m = cab.reindex(a.index)[["alt", "lat", "lon"]]
    ok = m["alt"].notna().to_numpy()
    return a[ok], m[ok], grid
