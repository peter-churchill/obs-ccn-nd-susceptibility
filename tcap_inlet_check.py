#!/usr/bin/env python
"""TCAP (G-1, Feb 2013): was the UHSAS behind the CVI or the isokinetic inlet?

TCAP predates the inletcvi product, so there is no inlet-selector flag. Instead:
  CPC 3010 channel A = isokinetic inlet, channel B = CVI inlet (CPC file INSTRUMENT_INFO);
  CVI on = valid enhancement factor (pekour-cvi E_f) and CPC_B above a small threshold.
A sizer behind the CVI must follow CPC_B (jump when the CVI comes on, correlate with it while on);
one on the isokinetic inlet follows CPC_A (cf. CACTI: UHSAS after/before 0.96/1.04 at the valve switches).

    python tcap_inlet_check.py [data/aircraft/tcap]

Prints the UHSAS header comments that mention an inlet, then per flight and pooled:
median UHSAS / CPC_B and UHSAS / CPC_A on CVI-on 10-s points, log-log correlations with each,
and the after/before ratios of UHSAS, CPC_A and CPC_B at CVI on/off transitions.
"""
import glob
import os
import re
import sys
import warnings

import numpy as np
import pandas as pd

warnings.simplefilter("ignore", RuntimeWarning)
ROOT = sys.argv[1] if len(sys.argv) > 1 else "data/aircraft/tcap"
CPC_B_ON = 1.0          # cm-3, raw CVI-side CPC above this = CVI sampling cloud residuals
WIN = 30                # s, window before/after a transition
SKIP = 10               # s, settling time skipped either side of a transition


def icartt(path):
    """Read an ICARTT (1001) file: returns (DataFrame, header lines). Missing values -> NaN."""
    with open(path, errors="replace") as fh:
        lines = fh.read().splitlines()
    # Data start: the first of 5 consecutive lines that begin with a time stamp (HH:MM:SS, YYYY-MM-DD or
    # seconds) and have the same number of fields. The ICARTT header count is not trusted (wrong in some
    # TCAP CPC files) and plain CSV files without an ICARTT header (pekour-cvi) work too.
    ts = re.compile(r"^\s*(\d{1,2}:\d{2}:\d{2}|\d{4}-\d{2}-\d{2}|\d+(\.\d+)?\s*,)")
    nf = [len(ln.rstrip(",").split(",")) for ln in lines]
    start = None
    for i in range(len(lines) - 5):
        if all(ts.match(lines[i + k]) and nf[i + k] == nf[i] and nf[i] >= 2
               and re.match(r"^\s*-?\d", lines[i + k].split(",")[1]) for k in range(5)):
            start = i
            break
    if start is None:
        raise SystemExit(f"{path}: could not find the start of the data")
    head = lines[:start]
    rows = [[x.strip() for x in r.rstrip(",").split(",")] for r in lines[start:] if r.strip()]
    ncol = pd.Series([len(r) for r in rows]).mode()[0]
    rows = [r for r in rows if len(r) == ncol]
    # column names: ICARTT variable list (the NV "name,unit" lines after the missing-value line) if it
    # fits; else the last header line with the right number of fields; else generic names
    cols = None
    for j in range(len(head) - 1):
        if re.match(r"^\s*-9999", head[j]) and j >= 2 and head[j - 2].strip().isdigit():
            nv = int(head[j - 2].strip())
            names = [h.split(",")[0].strip() for h in head[j + 1:j + 1 + nv]]
            if len(names) == nv and nv >= ncol - 1:
                cols = ["time"] + names[:ncol - 1]
            elif len(names) == nv:
                cols = ["time"] + names + [f"extra{k}" for k in range(ncol - 1 - nv)]
                print(f"  note: {os.path.basename(path)}: {nv} ICARTT variables but {ncol - 1} data columns; extras named extra*")
            break
    if cols is not None:
        return pd.DataFrame(rows, columns=cols), head
    for ln in reversed(head[-6:]):
        c = [x.strip() for x in ln.rstrip(",").split(",")]
        if len(c) == ncol:
            cols = c
            break
    if cols is None:
        print(f"  note: {os.path.basename(path)}: no header line with {ncol} names; last header line = {head[-1][:120]!r}")
        cols = ["time"] + [f"c{i}" for i in range(1, ncol)]
    return pd.DataFrame(rows, columns=cols), head


def flight_date(path):
    m = re.search(r"(20\d{6})", os.path.basename(path))
    return pd.Timestamp(m.group(1))


def to_time(col, day):
    s = col.astype(str).str.strip()
    if s.str.match(r"\d{4}-\d{2}-\d{2}").mean() > 0.5:          # YYYY-MM-DD HH:MM:SS
        return pd.to_datetime(s, format="mixed", errors="coerce")
    if s.str.contains(":").mean() > 0.5:                        # HH:MM:SS(.ss)
        return day + pd.to_timedelta(s, errors="coerce")
    return day + pd.to_timedelta(pd.to_numeric(s, errors="coerce"), unit="s")   # seconds of day


def num(df, c):
    x = pd.to_numeric(df[c], errors="coerce")
    return x.where(x > -7000)                                   # -9999 / -8888 / -7777 flags


def main():
    uf = sorted(glob.glob(os.path.join(ROOT, "uhsas", "*.txt")))
    if not uf:
        raise SystemExit(f"No UHSAS files under {ROOT}/uhsas")
    _, h = icartt(uf[0])
    print("UHSAS header lines mentioning inlet / CVI / isokinetic:")
    for ln in h:
        if re.search(r"inlet|cvi|isokin|iso-kin|sample", ln, re.I):
            print("  ", ln[:220])
    print()

    pooled, trans = [], []
    for f in uf:
        day = flight_date(f)
        tag = re.search(r"(20\d{6}[a-z]?)", os.path.basename(f)).group(1)
        cpcf = [p for p in glob.glob(os.path.join(ROOT, "cpc", "*")) if day.strftime("%Y%m%d") in p]
        cvif = [p for p in glob.glob(os.path.join(ROOT, "pekour-cvi", "*.txt")) if tag in p]
        if not cpcf or not cvif:
            print(f"{tag}: missing CPC or CVI file, skipped")
            continue
        U, _ = icartt(f)
        bins = [c for c in U.columns[1:] if re.match(r"^\d*\.?\d+$", c.split("(")[0].strip())] or list(U.columns[1:])
        ut = to_time(U.iloc[:, 0], day)
        ub = pd.concat([num(U, c) for c in bins], axis=1)
        uh = pd.Series(ub.sum(axis=1, min_count=1).values, index=ut).dropna()
        uh = uh[~uh.index.duplicated()].sort_index()
        if f == uf[0]:
            print(f"  UHSAS: summing {len(bins)} size bins ({bins[0]}-{bins[-1]} um); other columns: {[c for c in U.columns[1:] if c not in bins]}")

        cpcf = sorted(cpcf, key=lambda p: (tag not in p, p))          # prefer the file of the same flight (a/b)
        C, _ = icartt(cpcf[0])
        cA = [c for c in C.columns if re.search(r"conc_?a", c, re.I)]
        cB = [c for c in C.columns if re.search(r"conc_?b", c, re.I)]
        if not cA or not cB:
            print(f"  note: {os.path.basename(cpcf[0])}: columns {list(C.columns)}; taking columns 1, 2 as CPC A (iso), B (CVI)")
            cA, cB = [C.columns[1]], [C.columns[2]]
        cA, cB = cA[0], cB[0]
        ct = to_time(C.iloc[:, 0], day).dt.floor("s")
        cpc = pd.DataFrame({"A": num(C, cA).values, "B": num(C, cB).values}, index=ct)
        cpc = cpc[~cpc.index.duplicated()].sort_index()

        V, _ = icartt(cvif[0])
        vt = to_time(V.iloc[:, 0], day)
        ef = pd.Series(num(V, [c for c in V.columns if c.lower().startswith("e_f")][0]).values, index=vt)
        ef = ef[~ef.index.duplicated()].sort_index()

        s = cpc.join(ef.rename("ef"), how="left")
        s["on"] = (s.ef > 1) & (s.B > CPC_B_ON)
        # 10-s means centred on the UHSAS mid times
        g = s.rolling("10s", center=True).agg({"A": "median", "B": "median", "on": "mean"}).reindex(uh.index, method="nearest", tolerance=pd.Timedelta("2s"))
        d = pd.DataFrame({"U": uh, "A": g.A, "B": g.B, "fon": g.on}).dropna()
        on = d[(d.fon > 0.99) & (d.U > 0) & (d.B > 0) & (d.A > 0)]
        off = d[(d.fon < 0.01) & (d.U > 0) & (d.A > 0)]
        if len(on) >= 5:
            pooled.append(on.assign(flight=tag))
            print(f"{tag}: CVI-on 10-s pts {len(on):4d}  UHSAS/CPC_B {np.median(on.U / on.B):7.2f}  UHSAS/CPC_A {np.median(on.U / on.A):5.2f}"
                  f"  r(logU,logB) {np.corrcoef(np.log(on.U), np.log(on.B))[0, 1]:5.2f}  r(logU,logA) {np.corrcoef(np.log(on.U), np.log(on.A))[0, 1]:5.2f}"
                  f"  | CVI-off UHSAS/CPC_A {np.median(off.U / off.A) if len(off) else np.nan:5.2f}")
        else:
            print(f"{tag}: only {len(on)} CVI-on 10-s points")

        # transitions on the 1-s CVI-on series (only switches that stay put for WIN s)
        o = s.on.astype(int)
        for ts in o.index[1:][np.diff(o.values) != 0]:
            new = int(o.loc[ts])
            bef = s.loc[ts - pd.Timedelta(seconds=SKIP + WIN):ts - pd.Timedelta(seconds=SKIP)]
            aft = s.loc[ts + pd.Timedelta(seconds=SKIP):ts + pd.Timedelta(seconds=SKIP + WIN)]
            if len(bef) < WIN * 0.8 or len(aft) < WIN * 0.8 or bef.on.mean() != 1 - new or aft.on.mean() != new:
                continue
            ub_ = uh[(uh.index >= bef.index[0]) & (uh.index <= bef.index[-1])].median()
            ua_ = uh[(uh.index >= aft.index[0]) & (uh.index <= aft.index[-1])].median()
            trans.append((new, ua_ / ub_, aft.A.median() / bef.A.median(),
                          aft.B.median() / max(bef.B.median(), 0.1)))

    print()
    if pooled:
        P = pd.concat(pooled)
        print(f"POOLED CVI-on ({len(P)} pts, {P.flight.nunique()} flights): median UHSAS/CPC_B {np.median(P.U / P.B):.2f}, "
              f"UHSAS/CPC_A {np.median(P.U / P.A):.2f}; r(logU,logB) {np.corrcoef(np.log(P.U), np.log(P.B))[0, 1]:.2f}, "
              f"r(logU,logA) {np.corrcoef(np.log(P.U), np.log(P.A))[0, 1]:.2f}")
    T = pd.DataFrame(trans, columns=["to_on", "U", "A", "B"])
    for k, lab in ((1, "CVI comes ON "), (0, "CVI goes OFF")):
        q = T[T.to_on == k]
        if len(q):
            print(f"{lab}: n={len(q):3d}  median after/before  UHSAS {q.U.median():.2f}  CPC_A {q.A.median():.2f}  CPC_B {q.B.median():.2f}")
    print("\nReading: behind the CVI -> UHSAS moves with CPC_B (big jump/drop, r(logU,logB) high);"
          "\n         on the isokinetic inlet -> UHSAS moves with CPC_A (ratios ~1 when only CPC_B changes).")


if __name__ == "__main__":
    main()
