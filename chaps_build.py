#!/usr/bin/env python
"""CHAPS 2007 (DOE G-1, Ponca City, cumulus humilis): leg-based pairing of in-cloud droplet number with the
below-cloud aerosol on the same flight track, in the aircraft_build.py output layout.

The public G-1 files (IOP archive 2007/pnc/chaps/DOE_G1_RAF) carry no position, so passes cannot be paired by
distance and cloud base as in aircraft_build.py. Instead the flight guide (Instrument Guide (071130).xls) lists every
leg with its UTC start/end and a name <track>_<level>: bc below cloud, ic in cloud, ac above cloud, flown back and
forth between the same waypoints (AB and BA are one track). For each flight:

    droplets  CAS (2-50 um, ambient), 1 s; in cloud where Nd >= --min-nd and LWC >= --min-lwc
    passes    contiguous in-cloud stretches (gap <= --gap s, >= --seg-min s) inside each ic leg = one row
    aerosol   mean dN/dlogDp of the clear-air scans (CAS Nd < --clear-nd) inside the bc leg of the same track;
              DMA (Wang, 1-min scans, 17-410 nm, isokinetic inlet; default) or PCASP (Hubbe, 1 s, 0.09-3 um)

Rows of one track share that track's below-cloud aerosol; quicklook's bootstrap resamples whole flights, so the
shared aerosol does not shrink the interval. Leg pairing replaces the near-base screen: ic legs are flown at a chosen
level in the cloud, not necessarily near its base, so alt / above_base are NaN.

Units: CAS and PCASP columns are taken as number per bin (ambient T and P, file comments); the DMA as dN/dlog10Dp
(ambient P and T inside the DMA, its readme). A PCASP vs DMA check of N(>100 nm) over the overlapping range is printed.

    python chaps_build.py                     # DMA -> results/aircraft/chaps_aircraft.nc
    python chaps_build.py --aerosol pcasp     # -> results/aircraft/chaps_aircraft_pcasp.nc
    python arm_ena_nd_pnsd.py quicklook results/aircraft/chaps_aircraft.nc --min-cloud-frac 0.5
"""
import argparse
import glob
import os
import re
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from arm_ena_nd_pnsd import RADII_NM, cumulative_above  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--root", default="data/aircraft/chaps")
ap.add_argument("--aerosol", choices=["dma", "pcasp"], default="dma")
ap.add_argument("--out", default=None)
ap.add_argument("--nd-dmin", type=float, default=2.0)
ap.add_argument("--nd-dmax", type=float, default=50.0)
ap.add_argument("--min-nd", type=float, default=10.0)
ap.add_argument("--min-lwc", type=float, default=0.05)
ap.add_argument("--clear-nd", type=float, default=10.0, help="clear air: CAS Nd below this (cm-3) and LWC < --clear-lwc; the CAS reads 2-4 cm-3 of haze/coarse particles below base, so 1 removes every below-cloud scan")
ap.add_argument("--clear-lwc", type=float, default=0.01)
ap.add_argument("--gap", type=float, default=5.0)
ap.add_argument("--seg-min", type=int, default=10)
ap.add_argument("--min-scans", type=int, default=3, help="DMA scans (or 30 x PCASP seconds) needed in the bc leg")
ap.add_argument("--diag", action="store_true", help="print per-leg counts (CAS rows, in-cloud s, aerosol scans before/after the clear-air screen)")
a = ap.parse_args()
out = a.out or f"results/aircraft/chaps_aircraft{'' if a.aerosol == 'dma' else '_pcasp'}.nc"


# ---------- flight guide legs ----------
def legs():
    f = glob.glob(os.path.join(a.root, "flight_instrument_guide", "*.xls*"))
    if not f:
        sys.exit("No flight guide .xls in flight_instrument_guide/")
    x = pd.read_excel(f[0], sheet_name=None, header=None)
    rows = []
    for name, d in x.items():
        m = re.match(r"^(\d{2})(\d{2})(\d{2})([ab]?)$", str(name))
        if not m:
            continue
        day = pd.Timestamp(2000 + int(m.group(1)), int(m.group(2)), int(m.group(3)))
        for _, r in d.iterrows():
            v = [str(z).strip() for z in r.tolist() if pd.notna(z)]
            hit = [i for i, z in enumerate(v) if re.match(r"^[A-Z]{1,2}_?[a-z]+\d*$", z)]
            for i in hit:
                if i + 2 < len(v) and re.match(r"\d{1,2}:\d{2}", v[i + 1]) and re.match(r"\d{1,2}:\d{2}", v[i + 2]):
                    leg = v[i].strip()
                    tr, lev = (leg.split("_") + [""])[:2]
                    t0 = day + pd.to_timedelta(v[i + 1][-8:] if len(v[i + 1]) > 5 else v[i + 1] + ":00")
                    t1 = day + pd.to_timedelta(v[i + 2][-8:] if len(v[i + 2]) > 5 else v[i + 2] + ":00")
                    rows.append(dict(flight=name, day=day, leg=leg, track="".join(sorted(tr)), level=lev[:2], t0=t0, t1=t1))
    L = pd.DataFrame(rows)
    print(f"Flight guide: {len(L)} legs on {L.flight.nunique()} flights; levels {L.level.value_counts().to_dict()}")
    return L


def fid(sheet):
    """Flight-guide sheet name -> probe file id: '070624' -> '070624a', '070623a' stays."""
    return sheet if sheet[-1].isalpha() else sheet + "a"


# ---------- BNL 1-s probe tables (CAS, PCASP) ----------
def bnl_table(path):
    """BNL 1-s probe table: header row 'Date<TAB>Time<TAB>...<TAB>... Bin 1 ...', units row '(lo-hi um)' per bin column.
    Bin columns are found by their 'Bin N' names, so derived columns (totals, LWC, flow) are never read as bins."""
    with open(path, errors="replace") as fh:
        lines = fh.read().splitlines()
    h = next(i for i, l in enumerate(lines) if re.match(r"^\s*Date\s+Time", l))
    tab = "\t" in lines[h]
    split = (lambda l: [z.strip() for z in l.split("\t")]) if tab else (lambda l: l.split())
    names, units = split(lines[h]), split(lines[h + 1])
    idx = [i for i, n in enumerate(names) if re.search(r"\bBin\s*\d+\s*$", n)]
    if not tab or not idx:
        sys.exit(f"{path}: header is not tab-separated or has no 'Bin N' columns: {names[:6]} ... {names[-4:]}")
    rows = [split(l) for l in lines[h + 2:] if l.strip()]
    n = max(len(r) for r in rows[:200])
    D = pd.DataFrame([r + [""] * (n - len(r)) for r in rows])
    ts = D[0] + " " + D[1]
    good = ts[~ts.str.contains("[a-z]{2}", regex=True)]            # skip a 'yyyy-mm-dd hh:mm:ss.ss' format row
    fmt = next((f for f in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S", "%m/%d/%Y %H:%M:%S", "%d-%b-%Y %H:%M:%S",
                            "%m/%d/%y %H:%M:%S", "%Y%m%d %H:%M:%S")
                if pd.to_datetime(good.iloc[:20], format=f, errors="coerce").notna().all()), "mixed")
    t = pd.to_datetime(ts, format=fmt, errors="coerce")
    c1 = next((l for l in lines[:h] if l.startswith("Const 1")), "")
    c1v = [float(z) for z in re.findall(r"\d+\.\d+", c1)]
    lo, up = [], []
    for i in idx:
        m = re.search(r"\(([\dNa.]+)\s*-\s*([\d.]+)\s*um\)", units[i] if i < len(units) else "")
        if not m:
            sys.exit(f"{path}: no '(lo-hi um)' edge under column {names[i]!r}: {units[i] if i < len(units) else ''!r}")
        lo.append(float(m.group(1)) if m.group(1) != "NaN" else (c1v[0] if c1v else np.nan))
        up.append(float(m.group(2)))
    lo, up = np.array(lo), np.array(up)
    X = D.iloc[:, idx].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    X = np.array(X, copy=True)
    X[X < 0] = np.nan
    ok = t.notna().to_numpy()
    if a.diag:
        other = [nm for i, nm in enumerate(names) if i not in idx][2:]
        first = X[ok][np.isfinite(X[ok]).any(axis=1)][:1]
        print(f"    {os.path.basename(path)}: time format {fmt!r}, first {good.iloc[0]!r}; {len(idx)} bin columns "
              f"({names[idx[0]]!r}..{names[idx[-1]]!r}), lo {np.round(lo[:3], 3).tolist()}.. up ..{np.round(up[-2:], 3).tolist()}; "
              f"other columns {other}; first finite row {np.round(first[0, :8], 3).tolist() if len(first) else None}")
    bad = ~(up > lo)
    if bad.any():
        print(f"    {os.path.basename(path)}: dropping {bad.sum()} bin(s) with upper <= lower edge: {list(zip(lo[bad], up[bad]))}")
        lo, up, X = lo[~bad], up[~bad], X[:, ~bad]
    # unit check: sum of bins vs the file's own total column (1 = per-bin concentration, as assumed)
    tot = next((i for i, nm in enumerate(names) if re.search(r"tot\s*N$", nm)), None)
    if tot is not None:
        T = pd.to_numeric(D.iloc[:, tot], errors="coerce").to_numpy(float)
        sb = np.nansum(X, axis=1)
        m = ok & np.isfinite(T) & (T > 1) & np.isfinite(X).all(axis=1)
        if m.sum() > 10:
            r = sb[m] / T[m]
            print(f"    {os.path.basename(path)} [{names[tot]}]: sum of bins / total median {np.median(r):.2f} "
                  f"(IQR {np.percentile(r, 25):.2f}-{np.percentile(r, 75):.2f}, n={m.sum()})")
    return pd.DatetimeIndex(t[ok]).floor("s"), X[ok], lo, up


def cas_flight(path):
    t, X, lo, up = bnl_table(path)
    w = np.clip((np.log10(np.minimum(up, a.nd_dmax)) - np.log10(np.maximum(lo, a.nd_dmin))) / np.log10(up / lo), 0, 1)
    nd = np.nansum(X * w[None, :], axis=1)
    dc = np.sqrt(lo * up) * 1e-4                                       # cm
    lwc = np.nansum(X * w[None, :] * (np.pi / 6) * dc ** 3, axis=1) * 1e6   # g m-3
    nd[np.all(np.isnan(X), axis=1)] = np.nan
    c = pd.DataFrame({"Nd": nd, "LWC": lwc}, index=t)
    return c[~c.index.duplicated()].sort_index()


# ---------- aerosol ----------
def dma_flight(day):
    f = glob.glob(os.path.join(a.root, "wang-dma", f"DMA_f*_{day:%Y%m%d}.dat"))
    if not f:
        return None, None
    dp = np.array([float(z) for z in open(os.path.join(a.root, "wang-dma", "Dp(nm).dat")).read().split()])
    parts = []
    for ff in f:
        v = np.loadtxt(ff, ndmin=2)
        t = day + pd.to_timedelta(v[:, 0], unit="h")
        X = np.array(v[:, 4:4 + len(dp)], copy=True)
        X[X < 0] = np.nan
        parts.append(pd.DataFrame(X, index=t.round("s")))
    return pd.concat(parts).sort_index(), dp


def pcasp_flight(fl):
    f = glob.glob(os.path.join(a.root, "hubbe-pcasp", f"{fid(fl)}_1.txt"))
    if not f:
        return None, None
    t, X, lo, up = bnl_table(f[0])
    dlog = np.log10(up / lo)
    A = pd.DataFrame(X / dlog[None, :], index=t)
    return A[~A.index.duplicated()].sort_index(), np.sqrt(lo * up) * 1000.0


L = legs()
cut_nm = 2.0 * RADII_NM
rows, specs, grid = [], [], None
chk = []
for fl, g in L.groupby("flight"):
    day = g.day.iloc[0]
    cf = glob.glob(os.path.join(a.root, "senum-cas", f"{fid(fl)}_1.txt"))
    if not cf:
        print(f"  {fl}: no CAS file, skipped")
        continue
    c = cas_flight(cf[0])
    if c.Nd.notna().sum() == 0:
        print(f"  {fl}: CAS has no data, skipped")
        continue
    A, dp = dma_flight(day) if a.aerosol == "dma" else pcasp_flight(fl)
    if A is None:
        print(f"  {fl}: no {a.aerosol.upper()} file, skipped")
        continue
    if grid is None:
        grid = dp
    if a.aerosol == "dma":                        # PCASP vs DMA check over the overlap, clear air
        P, pdp = pcasp_flight(fl)
        if P is not None:
            if len(A):
                n_d = cumulative_above(A.to_numpy(), dp, np.array([100.0]), None)[:, 0]
                Pm = P.resample("1min").mean().reindex(A.index, method="nearest", tolerance=pd.Timedelta("40s"))
                n_p = cumulative_above(Pm.to_numpy(), pdp, np.array([100.0]), None)[:, 0]
                cn = c.reindex(A.index, method="nearest", tolerance=pd.Timedelta("30s"))
                clr = ((cn.Nd < a.clear_nd) & (cn.LWC < a.clear_lwc)).to_numpy()
                r = n_p / n_d
                r = r[clr & np.isfinite(r) & (n_d > 10)]
                if len(r):
                    chk.append((fl, np.median(r), len(r)))
    wet = c.index[(c.Nd >= a.clear_nd) | (c.LWC >= a.clear_lwc)]
    ws = pd.Series(1.0, index=wet).reindex(pd.date_range(c.index.min(), c.index.max(), freq="1s"), fill_value=0.0)
    ws = ws.rolling(5, center=True, min_periods=1).max()
    incl = (c.Nd >= a.min_nd) & (c.LWC >= a.min_lwc)
    q = c.Nd.quantile([.1, .5, .9, .99]).round(2).tolist()
    print(f"  {fl}: CAS {c.index.min():%H:%M}-{c.index.max():%H:%M} ({len(c)} s), Nd p10/50/90/99 {q}, "
          f"not clear {100 * ((c.Nd >= a.clear_nd) | (c.LWC >= a.clear_lwc)).mean():.0f}%, in-cloud {incl.sum()} s, LWC max {c.LWC.max():.2f}; "
          f"{a.aerosol.upper()} {A.index.min():%H:%M}-{A.index.max():%H:%M} ({len(A)} rows); "
          f"legs {g.leg.tolist()[0]} {g.t0.min():%H:%M} .. {g.t1.max():%H:%M}")
    if a.diag:
        for _, lg in g.iterrows():
            cs = c[(c.index >= lg.t0) & (c.index <= lg.t1)]
            sa = A[(A.index >= lg.t0) & (A.index <= lg.t1)]
            clr = (ws.reindex(sa.index.floor("s")).fillna(1).to_numpy() == 0).sum()
            print(f"    {lg.leg:8s} [{lg.track}/{lg.level}] {lg.t0:%H:%M:%S}-{lg.t1:%H:%M:%S}: CAS {len(cs)} s, "
                  f"median Nd {cs.Nd.median():.2f}, in-cloud {int(((cs.Nd >= a.min_nd) & (cs.LWC >= a.min_lwc)).sum())} s; "
                  f"aerosol {len(sa)} rows, {clr} clear")
    for tr, gt in g.groupby("track"):
        bc, ic = gt[gt.level == "bc"], gt[gt.level == "ic"]
        if bc.empty or ic.empty:
            continue
        for _, legi in ic.iterrows():
            b = bc.iloc[np.argmin(np.abs((bc.t0 - legi.t0).dt.total_seconds()))]   # nearest bc leg in time
            sel = A[(A.index >= b.t0) & (A.index <= b.t1)]
            sel = sel[ws.reindex(sel.index.floor("s")).fillna(1).to_numpy() == 0]
            need = a.min_scans if a.aerosol == "dma" else 30 * a.min_scans
            if len(sel) < need:
                continue
            spec = np.nanmean(sel.to_numpy(), axis=0)
            s = c[(c.index >= legi.t0) & (c.index <= legi.t1)]
            inc = (s.Nd >= a.min_nd) & (s.LWC >= a.min_lwc)
            s = s[inc]
            if s.empty:
                continue
            sid = (s.index.to_series().diff().dt.total_seconds().fillna(1e9) > a.gap).cumsum().to_numpy()
            for k in np.unique(sid):
                p = s[sid == k]
                if len(p) < a.seg_min:
                    continue
                tm = (p.index[0] + (p.index[-1] - p.index[0]) / 2).floor("s")
                rows.append(dict(time=tm, flight=fl, track=tr, ic_leg=legi.leg, bc_leg=b.leg, Nd=p.Nd.mean(),
                                 Nd_iqr_ratio=p.Nd.quantile(.75) / max(p.Nd.quantile(.25), 1e-9), LWC=p.LWC.median(),
                                 duration_s=(p.index[-1] - p.index[0]).total_seconds() + 1, n_s=len(p),
                                 n_aer_s=len(sel), aer_dt_s=abs((tm - (b.t0 + (b.t1 - b.t0) / 2)).total_seconds())))
                specs.append(spec)
if not rows:
    sys.exit("No in-cloud pass with below-cloud aerosol on the same track.")
if chk:
    print("PCASP / DMA N(>100 nm), clear air, per flight: " + ", ".join(f"{f} {m:.2f} (n={n})" for f, m, n in chk)
          + f"; median {np.median([m for _, m, _ in chk]):.2f}")
order = np.argsort(pd.DataFrame(rows).time.values, kind="stable")
d = pd.DataFrame(rows).iloc[order].reset_index(drop=True)
S = np.array(specs)[order]
ccn = cumulative_above(S, grid, cut_nm, None)
band = cumulative_above(S, grid, np.array([grid.min(), 20.0, 70.0, 100.0, 500.0]), None)
t = pd.DatetimeIndex(d.time)
print(f"Paired passes: {len(d)} on {d.flight.nunique()} flights ({d.groupby('flight').size().to_dict()}); "
      f"median Nd {d.Nd.median():.0f}, median N(>100 nm) {np.nanmedian(ccn[:, np.argmin(abs(cut_nm - 100))]):.0f} cm-3; "
      f"below-cloud leg median {d.aer_dt_s.median() / 60:.0f} min from the pass")
nanv = np.full(len(d), np.nan)
ds = xr.Dataset(
    {"CDNC": ("time", d.Nd.to_numpy(), {"units": "cm-3", "long_name": f"mean CAS droplet number {a.nd_dmin:g}-{a.nd_dmax:g} um per in-cloud pass"}),
     "CCN": (("time", "radius"), ccn, {"units": "cm-3", "long_name": f"N(D > 2*radius), mean {a.aerosol.upper()} spectrum of the same-track below-cloud leg"}),
     "cloud_frac": ("time", np.ones(len(d)), {"units": "1", "long_name": "every row is an in-cloud pass"}),
     "dNdlogDp": (("time", "aerosol_diameter"), S, {"units": "cm-3"}),
     **{k: ("time", d[k].to_numpy(dtype=float)) for k in ["LWC", "duration_s", "n_s", "Nd_iqr_ratio", "n_aer_s", "aer_dt_s"]},
     **{k: ("time", nanv) for k in ["alt", "lat", "lon", "cloud_base", "above_base", "aer_alt", "aer_dist_km"]},
     "N_tot": ("time", band[:, 0]), "N_aitken_20_100": ("time", band[:, 1] - band[:, 3]),
     "N70_500": ("time", band[:, 2] - np.nan_to_num(band[:, 4])),
     "ic_leg": ("time", d.ic_leg.to_numpy(dtype=str)), "bc_leg": ("time", d.bc_leg.to_numpy(dtype=str))},
    coords={"time": t.values, "radius": ("radius", RADII_NM, {"units": "nm"}), "diameter": ("radius", cut_nm, {"units": "nm"}),
            "aerosol_diameter": ("aerosol_diameter", grid, {"units": "nm"})},
    attrs={"site": f"CHAPS (G-1, June 2007, {a.aerosol.upper()})", "cloud_dir": os.path.abspath(os.path.join(a.root, "senum-cas")),
           "aerosol_dir": os.path.abspath(os.path.join(a.root, "wang-dma" if a.aerosol == "dma" else "hubbe-pcasp")),
           "settings": " ".join(f"{k}={v}" for k, v in vars(a).items()),
           "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "note": "One row per near-base cloud pass is replaced here by one row per in-cloud pass inside an ic leg; aerosol from the "
                   "below-cloud (bc) leg of the same track and flight (flight guide), no position in the public files (chaps_build.py)."})
os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
if os.path.exists(out):
    os.remove(out)
ds.to_netcdf(out)
print(f"Wrote {out}. Run: python arm_ena_nd_pnsd.py quicklook {out} --min-cloud-frac 0.5")
