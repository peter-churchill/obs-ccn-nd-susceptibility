"""Readers for the ARM TCAP G-1 flights (Feb 2013 winter IOP; July 2012 where an aerosol sizer was ordered),
returning the same objects as aircraft_build.read_cloud / read_aerosol so the below-cloud pairing runs unchanged.

Folder layout (data/aircraft/tcap/):
    cdp/    aaf.cdp001s.g1.tcap.<date><a|b>.<hhmmss>.a1.txt   1 Hz CDP; line 1 names + bin lower edges (um),
                                                                  line 2 bin upper edges, then hh:mm:ss rows
    uhsas/  aaf.uhsasa010s.g1.tcap.<date><a|b>.<hhmmss>.a2.txt  10-s UHSAS (ICARTT-like; 99 bins 0.06-0.99 um,
                                                                  Num_Conc, three unnamed extra columns)
    iwg1/   aaf.iwg1001s.g1.TCAP.<date>.<hhmmss>.a1.txt         1 Hz IWG1 state: position, T, p, vertical wind
    docs/   uhsas_bins_TCAP2013.txt (bin edges, used if it parses)

Checks printed on reading (no unit is assumed silently):
- CDP: the bin columns are compared with the file's own Number(#/cc): per-bin concentrations if they sum to it,
  dN/dlogD if sum(bins * dlogD) does. Nd is then summed over dmin-dmax (fraction of each bin inside, in log D).
- UHSAS: the same against Num_Conc, so the spectrum is returned as dN/dlogDp whatever the file stores.
- The UHSAS sat on the isokinetic inlet throughout (tcap_inlet_check.py: no change at the CVI valve switches),
  so no seconds are removed for the CVI. Each 10-s record is spread over the 10 seconds it covers, so the
  1-s logic in aircraft_build (cloud mask, --min-aer seconds) works as for the 1-Hz probes.
- Units: the TCAP UHSAS headers do not say STP or ambient; values are used as stored (stated in the output).
"""
import glob
import os
import re
import sys

import numpy as np
import pandas as pd

_DATE = re.compile(r"\.(20\d{6})([ab]?)\.")


def _flights(folder, pattern):
    out = {}
    for f in sorted(glob.glob(os.path.join(folder, pattern))):
        m = _DATE.search(os.path.basename(f))
        if m:
            out.setdefault(m.group(1) + m.group(2), f)
    return out


def _day(path):
    return pd.Timestamp(_DATE.search(os.path.basename(path)).group(1))


def _clock(col, day):
    """hh:mm:ss(.ss) strings on a flight day -> timestamps; past-midnight rows move to the next day."""
    t = day + pd.to_timedelta(col.astype(str).str.strip(), errors="coerce")
    back = t.diff().dt.total_seconds() < -43200
    if back.any():
        t = t + pd.to_timedelta(back.cumsum().clip(upper=1) * 86400, unit="s")
    return t


def read_iwg1(nav_dir):
    """All IWG1 files -> 1-s DataFrame with alt (GPS MSL, m), lat, lon, plus T (K), P (hPa), w (m s-1)."""
    parts = []
    for f in sorted(glob.glob(os.path.join(nav_dir, "aaf.iwg1*"))):
        with open(f, errors="replace") as fh:
            lines = fh.read().splitlines()
        h = next((i for i, l in enumerate(lines) if l.startswith("IWG1,Date_Time")), None)
        if h is None:
            print(f"  IWG1: no 'IWG1,Date_Time' header in {os.path.basename(f)}, skipped")
            continue
        names = [x.strip() for x in lines[h].split(",")]
        rows = [l.split(",") for l in lines[h + 2:] if l.startswith("IWG1,")]
        n = len(names)
        d = pd.DataFrame([r[:n] + [""] * (n - len(r)) for r in rows], columns=names)
        t = pd.to_datetime(d["Date_Time"].str.strip(), errors="coerce")
        num = lambda c: pd.to_numeric(d[c], errors="coerce").where(lambda x: x > -9000).to_numpy()   # noqa: E731
        df = pd.DataFrame({"alt": num("GPS_MSL_Alt"), "lat": num("Lat"), "lon": num("Lon"),
                           "T": num("Ambient_Temp") + 273.15, "P": num("Static_Press"), "w": num("Vert_Wind_Spd")},
                          index=t.dt.floor("s"))
        parts.append(df[df.index.notna()])
    if not parts:
        sys.exit(f"No usable IWG1 files in {nav_dir}")
    nav = pd.concat(parts).sort_index()
    return nav[~nav.index.duplicated()]


def _per_bin_or_dlog(bins, total, dlog, label):
    """'bin' if the bin columns are concentrations per bin, 'dlog' if dN/dlogD; decided against the file total."""
    ok = np.isfinite(total) & (total > 1)
    if ok.sum() < 30:
        return None, np.nan, np.nan
    s_bin = np.nansum(bins[ok], axis=1) / total[ok]
    s_dlog = np.nansum(bins[ok] * dlog[None, :], axis=1) / total[ok]
    rb, rd = np.nanmedian(s_bin), np.nanmedian(s_dlog)
    form = "bin" if abs(np.log(rb)) < abs(np.log(rd)) else "dlog"   # files with < 30 usable rows: None (read as per bin)
    return form, rb, rd


def read_cloud_tcap(cloud_dir, dmin, dmax, nav_dir):
    """1-Hz CDP droplet number (cm-3) over dmin-dmax um and LWC (g m-3), plus position from IWG1."""
    nav = read_iwg1(nav_dir)
    parts, checks = [], []
    for fl, f in _flights(cloud_dir, "aaf.cdp*.txt").items():
        with open(f, errors="replace") as fh:
            l1 = fh.readline().rstrip("\n").split(",")
            l2 = fh.readline().rstrip("\n").split(",")
        lo = np.array([float(x) for x in l1[5:] if x.strip()])
        up = np.array([float(x) for x in l2[5:] if x.strip()])
        d = pd.read_csv(f, skiprows=2, header=None)
        t = _clock(d[0], _day(f))
        b = np.array(d.iloc[:, 5:5 + len(lo)].to_numpy(float), copy=True)
        b[b < 0] = np.nan
        dlog = np.log10(up / lo)
        form, rb, rd = _per_bin_or_dlog(b, d[2].to_numpy(float), dlog, "CDP")
        checks.append((fl, form, rb, rd))
        per_bin = b if form != "dlog" else b * dlog[None, :]
        w = np.clip((np.log10(np.minimum(up, dmax)) - np.log10(np.maximum(lo, dmin))) / dlog, 0, 1)
        nd = np.nansum(per_bin * w[None, :], axis=1)
        nd[np.all(np.isnan(b), axis=1)] = np.nan
        lwc = np.array(pd.to_numeric(d[1], errors="coerce").to_numpy(float), copy=True)
        c = pd.DataFrame({"Nd": nd, "LWC": lwc}, index=t.dt.floor("s"))
        parts.append(c[c.index.notna()])
    if not parts:
        sys.exit(f"No CDP files in {cloud_dir}")
    forms = pd.Series([x[1] for x in checks]).value_counts().to_dict()
    med_b = np.nanmedian([x[2] for x in checks]); med_d = np.nanmedian([x[3] for x in checks])
    print(f"CDP: {len(checks)} flights; bins read as {forms} (sum(bins)/Number median {med_b:.2f}, "
          f"sum(bins*dlogD)/Number {med_d:.2f}); Nd over {dmin:g}-{dmax:g} um")
    c = pd.concat(parts).sort_index()
    c = c[~c.index.duplicated()].join(nav[["alt", "lat", "lon"]], how="inner")
    return c


def _uhsas_file(path):
    """UHSAS file -> (times, bins array, bin lower edges um, Num_Conc). Data start found from the rows."""
    with open(path, errors="replace") as fh:
        lines = fh.read().splitlines()
    ts = re.compile(r"^\s*(\d{4}-\d{2}-\d{2}|\d{1,2}:\d{2}:\d{2})")
    start = next(i for i in range(len(lines) - 5) if all(ts.match(lines[i + k]) for k in range(5)))
    head = lines[:start]
    edges = [float(m.group(1)) for l in head for m in [re.match(r"^\s*(\d*\.\d+)\s*,\s*um", l)] if m]
    names_extra = [l.split(",")[0].strip() for l in head if re.match(r"^\s*(Num_Conc|Total|N_?tot|Conc)", l, re.I)]
    rows = [r.rstrip(",").split(",") for r in lines[start:] if r.strip()]
    n = pd.Series([len(r) for r in rows]).mode()[0]
    D = pd.DataFrame([r for r in rows if len(r) == n])
    t = D[0].str.strip()
    t = pd.to_datetime(t, errors="coerce") if t.str.match(r"\d{4}-").mean() > 0.5 else _clock(t, _day(path))
    X = np.array(D.iloc[:, 1:].apply(pd.to_numeric, errors="coerce").to_numpy(float), copy=True)
    X[X < -7000] = np.nan
    nb = len(edges)
    bins, num = X[:, :nb], (X[:, nb] if X.shape[1] > nb and names_extra else np.full(len(X), np.nan))
    return pd.DatetimeIndex(t), bins, np.array(edges), num


def read_aerosol_tcap(aerosol_dir, nav_dir, cloud=None, clear_nd=1.0, pad_s=2, bins_file=None):
    """1-s UHSAS dN/dlogDp (cm-3, as stored) spread from the 10-s records, plus position; grid in nm."""
    nav = read_iwg1(nav_dir)
    files = _flights(aerosol_dir, "aaf.*.txt")          # UHSAS (Feb 2013) or PCASP (July 2012)
    if not files:
        sys.exit(f"No UHSAS files in {aerosol_dir}")
    frames, meta, grid, checks = [], [], None, []
    for fl, f in files.items():
        t, b, lo, num = _uhsas_file(f)
        up = np.r_[lo[1:], lo[-1] * (lo[-1] / lo[-2])]
        if bins_file and os.path.exists(bins_file):
            e = np.array([float(x) for x in re.findall(r"\d*\.\d+", open(bins_file).read())])
            if len(e) == len(lo) + 1:
                lo, up = e[:-1], e[1:]
            elif len(e) == 2 * len(lo):
                lo, up = e[0::2], e[1::2]
        dlog = np.log10(up / lo)
        form, rb, rd = _per_bin_or_dlog(b, num, dlog, "UHSAS")
        checks.append((fl, form, rb, rd))
        if form is None:                                 # no usable total column: AAF a1/a2 files store dN per bin
            print(f"  {fl}: no usable total to check the bin units against; taking them as per-bin counts")
            form = "bin"
        dnd = b / dlog[None, :] if form == "bin" else b
        g = np.sqrt(lo * up) * 1000.0
        if grid is None:
            grid = g
        elif len(g) != len(grid) or not np.allclose(g, grid, rtol=0.01):
            print(f"  UHSAS {fl}: different bin grid, skipped")
            continue
        # spread each 10-s record (mid time) over its 10 seconds
        tt, rows = [], []
        for k, ti in enumerate(t):
            if pd.isna(ti) or not np.isfinite(dnd[k]).any():
                continue
            for s in range(-5, 5):
                tt.append(ti.floor("s") + pd.Timedelta(seconds=s))
                rows.append(k)
        A = pd.DataFrame(dnd[rows], index=pd.DatetimeIndex(tt))
        A = A[~A.index.duplicated()]
        m = nav.reindex(A.index)[["alt", "lat", "lon"]]
        ok = m["alt"].notna().to_numpy()
        frames.append(A[ok])
        meta.append(m[ok])
    a = pd.concat(frames).sort_index()
    m = pd.concat(meta).sort_index()
    keep = ~a.index.duplicated()
    a, m = a[keep], m[keep]
    forms = pd.Series([x[1] for x in checks]).value_counts().to_dict()
    print(f"Aerosol: TCAP {os.path.basename(aerosol_dir.rstrip('/'))} ({grid[0]:.0f}-{grid[-1]:.0f} nm, as stored: STP/ambient not stated), {len(checks)} flights; "
          f"bins read as {forms} (sum(bins)/Num_Conc median {np.nanmedian([x[2] for x in checks]):.2f}, "
          f"sum(bins*dlogD)/Num_Conc {np.nanmedian([x[3] for x in checks]):.2f}); 10-s records spread to 1 s")
    if cloud is not None:
        wet = cloud.index[cloud["Nd"] >= clear_nd]
        if len(wet):
            ws = pd.Series(1, index=wet).resample("1s").max().fillna(0)
            ws = ws.rolling(2 * pad_s + 1, center=True, min_periods=1).max()
            hit = ws.reindex(a.index.floor("s")).fillna(0).to_numpy() > 0
            print(f"  droplet-probe cloud mask (Nd >= {clear_nd} cm-3, +/- {pad_s} s) removes {hit.mean():.0%} of aerosol seconds")
            a, m = a[~hit], m[~hit]
    return a, m, grid
