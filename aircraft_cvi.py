#!/usr/bin/env python
"""In-cloud aerosol from the ARM G-1 counterflow virtual impactor (CVI), for aircraft_build.py --aerosol-pairing cvi.

Imitates the twin-inlet pairing of Virtanen et al. (2025), where the aerosol of an in-cloud hour is the
total-inlet size distribution (droplet residuals + interstitial particles) of that same hour. On the G-1 the
two inlets alternate (inletcvi: inlet_selector 0 = CVI inlet, 1 = isokinetic inlet; cvi_mode 0 = CVI,
1 = under-kinetic, -1 = transition), so per cloud pass:

    residual spectrum     = raw FIMS (b1, unheated) while the CVI inlet samples cloud, / enhancement_factor
    interstitial spectrum = raw FIMS while the isokinetic inlet samples cloud
    total                 = residual + interstitial          (--cvi-component total, the default)

Seconds are used when the droplet probe is in cloud (Nd >= --min-nd, LWC >= --min-lwc) for +-cvi_cloud_pad s,
the inlet state has been steady for --cvi-settle s, the enhancement factor is within [--cvi-ef-min, --cvi-ef-max],
the aircraft is within --max-above-base of the local cloud base, within --cvi-dist km of the pass and within
--cvi-dt s of its start/end. The merged aerosolsd product blanks FIMS while cvi_flag == 1; the raw FIMS keeps it.

Closure check (stored per pass, summarised on screen): residual number over the FIMS range against droplet number
above the CVI cut size (cloud probe, same seconds), and against the CVI-side CPC (cpcfcvi_concentration / EF) when
the merged met file carries it. Droplets smaller than the cut (about 10 um) leave no residual in the CVI, so the
residual (and the total) misses them; Nd_above_cut / CDNC says how much of the droplet population that is.
"""
import glob
import os
import sys
import warnings

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from arm_ena_nd_pnsd import cumulative_above  # noqa: E402

CVI_VARS = ("enhancement_factor", "cvi_cut_size", "inlet_selector", "cvi_mode")
CVI_OUT = {
    "n_res_s": ("1", "CVI-inlet in-cloud seconds used for the residual spectrum"),
    "n_int_s": ("1", "isokinetic-inlet in-cloud seconds used for the interstitial spectrum"),
    "res_dt_s": ("s", "median time of the residual seconds from the pass centre"),
    "int_dt_s": ("s", "median time of the interstitial seconds from the pass centre"),
    "cvi_ef": ("1", "median CVI enhancement factor over the residual seconds"),
    "cvi_cut_um": ("um", "median CVI cut size over the residual seconds"),
    "N_res": ("cm-3", "residual number over the FIMS range (EF-corrected)"),
    "N_int": ("cm-3", "interstitial number over the FIMS range"),
    "Nd_above_cut": ("cm-3", "droplet number above the CVI cut size, cloud probe, residual seconds"),
    "N_res_cpc": ("cm-3", "CVI-side CPC number / enhancement factor, residual seconds"),
}


def _files(folder):
    return sorted(glob.glob(os.path.join(folder, "*.nc")) + glob.glob(os.path.join(folder, "*.cdf"))) if folder else []


def _sibling(folder, pattern):
    hits = sorted(glob.glob(os.path.join(os.path.dirname(os.path.normpath(folder)), pattern)))
    return hits[0] if hits else None


def _km(lat1, lon1, lat2, lon2):
    p = np.pi / 180.0
    h = (np.sin((lat2 - lat1) * p / 2) ** 2
         + np.cos(lat1 * p) * np.cos(lat2 * p) * np.sin((lon2 - lon1) * p / 2) ** 2)
    return 2 * 6371.0 * np.arcsin(np.sqrt(h))


def _clean(ds, name):
    x = ds[name].values.astype(float)
    qc = f"qc_{name}"
    if qc in ds:
        bad = np.nan_to_num(ds[qc].values.astype(float), nan=1) != 0
        if bad.mean() < 0.95:                       # ignore a qc field that flags (nearly) everything
            x[bad] = np.nan
    return x


def read_state(cvi_dir, merged_dir):
    """1-Hz inlet state from <site>aafinletcviF1.c1, else from the merged met file's inletcvi_* variables;
    the CVI-side CPC (cpcfcvi_concentration) from the merged file when present."""
    st, src, cut_units = None, None, ""
    for folder, prefix in ((cvi_dir, ""), (merged_dir, "inletcvi_")):
        parts = []
        for f in _files(folder):
            with xr.open_dataset(f) as ds:
                if prefix + "enhancement_factor" not in ds:
                    continue
                n = ds.sizes["time"]
                d = {}
                for v in CVI_VARS:
                    name = prefix + v
                    d[v] = (_clean(ds, name) if v in ("enhancement_factor", "cvi_cut_size")
                            else ds[name].values.astype(float)) if name in ds else np.full(n, np.nan)
                cut_units = str(ds[prefix + "cvi_cut_size"].attrs.get("units", "")) if prefix + "cvi_cut_size" in ds else ""
                parts.append(pd.DataFrame(d, index=pd.DatetimeIndex(ds["time"].values).floor("s")))
        if parts:
            st, src = pd.concat(parts).sort_index(), folder
            break
    if st is None:
        sys.exit("No CVI inlet state: give --cvi-dir (<site>aafinletcviF1.c1) or a merged met folder with inletcvi_* variables.")
    st = st[~st.index.duplicated()]
    if "nm" in cut_units.lower():
        st["cvi_cut_size"] /= 1000.0
    cpc = []
    for f in _files(merged_dir):
        with xr.open_dataset(f) as ds:
            if "cpcfcvi_concentration" in ds:
                cpc.append(pd.Series(_clean(ds, "cpcfcvi_concentration"),
                                     index=pd.DatetimeIndex(ds["time"].values).floor("s")))
    if cpc:
        s = pd.concat(cpc).sort_index()
        st["cpc_cvi"] = s[~s.index.duplicated()].reindex(st.index)
    else:
        st["cpc_cvi"] = np.nan
    print(f"CVI state: {os.path.basename(os.path.normpath(src))}, {len(st)} s; cut size read as "
          f"{'nm -> um' if 'nm' in cut_units.lower() else 'um'} (units '{cut_units}'); "
          f"cvi_mode {'present' if st['cvi_mode'].notna().any() else 'absent (transitions caught by --cvi-settle only)'}; "
          f"CVI CPC {'present' if st['cpc_cvi'].notna().any() else 'absent'}")
    return st


class CVIPairing:
    def __init__(self, a, c, read_aerosol, read_cloud, merged_dir):
        if a.format != "arm":
            sys.exit("--aerosol-pairing cvi needs ARM G-1 files (--format arm).")
        fims_dir = a.fims_dir or _sibling(a.aerosol_dir, "*aaffimsF1.b1")
        cvi_dir = a.cvi_dir or _sibling(a.aerosol_dir, "*aafinletcviF1.c1")
        if not fims_dir:
            sys.exit("No raw FIMS folder (<site>aaffimsF1.b1) next to --aerosol-dir; give --fims-dir.")
        self.a = a
        st = read_state(cvi_dir, merged_dir)
        # raw FIMS b1 stores dN/dlogDp under the plain name "Number concentration" (checked at ACE-ENA: per-bin
        # reading gave 25 residuals per droplet and N(>100 nm) 1322 cm-3; dN/dlogDp gives 1.6 and 81)
        form = "dndlogdp" if a.aerosol_form == "auto" else a.aerosol_form
        F, _, self.dnm = read_aerosol(fims_dir, cloud=None, form=form)     # unheated seconds only
        F.index = F.index.floor("s")
        F = F[~F.index.duplicated()]

        ic = (c["Nd"] >= a.min_nd) & (c["LWC"] >= a.min_lwc)
        ic.index = ic.index.floor("s")
        ic = ic[~ic.index.duplicated()]
        incl = np.ones(len(st), bool)
        for k in range(-a.cvi_cloud_pad, a.cvi_cloud_pad + 1):
            incl &= ic.astype(float).reindex(st.index + pd.Timedelta(seconds=k)).fillna(0.0).to_numpy() > 0
        sel_inlet = st["inlet_selector"].to_numpy()
        mode = st["cvi_mode"].fillna(0).to_numpy()
        code = pd.Series(np.nan_to_num(sel_inlet, nan=-9) * 10 + mode, index=st.index)
        brk = (code.diff() != 0) | (st.index.to_series().diff().dt.total_seconds() != 1)
        age = code.groupby(brk.cumsum().to_numpy()).cumcount().to_numpy()
        steady = age >= a.cvi_settle
        ef = st["enhancement_factor"].to_numpy()
        ef_ok = (ef >= a.cvi_ef_min) & (ef <= a.cvi_ef_max)
        res = incl & steady & (sel_inlet == 0) & (mode == 0) & ef_ok
        itl = incl & steady & (sel_inlet == 1) & (mode != -1)

        pos = c[["alt", "lat", "lon"]].copy()
        pos.index = pos.index.floor("s")
        pos = pos[~pos.index.duplicated()]
        big = self.dnm >= 100
        self.parts = {}
        for key, m, scale in (("res", res, ef), ("int", itl, np.ones(len(st)))):
            t = st.index[m]
            X = F.reindex(t).to_numpy() / scale[m][:, None]
            good = np.isfinite(X).any(axis=1) & ~(X[:, big] > a.max_dndlogdp).any(axis=1)
            t, X = t[good], X[good]
            part = {"t": t, "X": X, "pos": pos.reindex(t)}
            if key == "res":
                part.update(ef=ef[m][good], cut=st["cvi_cut_size"].to_numpy()[m][good],
                            cpc=st["cpc_cvi"].to_numpy()[m][good] / ef[m][good])
            self.parts[key] = part
        r_, i_ = self.parts["res"], self.parts["int"]
        # drop FIMS bins that are often empty in cloud (the ~600 nm top bin at ACE-ENA): one empty bin in a pass
        # mean leaves N(>D) undefined for every cutoff below it
        allx = np.vstack([r_["X"], i_["X"]])
        fin = np.isfinite(allx).mean(axis=0) if len(allx) else np.ones(len(self.dnm))
        keep = fin >= a.cvi_min_bin_cover
        if (~keep).any():
            print(f"CVI pairing: dropped FIMS bins {np.round(self.dnm[~keep]).astype(int).tolist()} nm "
                  f"(finite in < {a.cvi_min_bin_cover:.0%} of in-cloud seconds)")
            self.dnm = self.dnm[keep]
            for part in (r_, i_):
                part["X"] = part["X"][:, keep]
        self.cut = float(np.nanmedian(r_["cut"])) if len(r_["t"]) else np.nan
        print(f"CVI pairing: {len(r_['t'])} residual s (CVI inlet, in cloud, steady >= {a.cvi_settle} s, "
              f"EF {a.cvi_ef_min:g}-{a.cvi_ef_max:g}; median EF {np.nanmedian(r_['ef']) if len(r_['t']) else np.nan:.1f}, "
              f"cut {self.cut:.1f} um), {len(i_['t'])} interstitial s (isokinetic, in cloud); "
              f"{(incl & (sel_inlet == 0)).sum() - res.sum()} in-cloud CVI s dropped (settling, EF, transition)")
        if np.isfinite(self.cut):
            cc = read_cloud(a.cloud_dir, self.cut, a.nd_dmax)
            cc.index = cc.index.floor("s")
            cc = cc[~cc.index.duplicated()]
            r_["nd_cut"] = cc["Nd"].reindex(r_["t"]).to_numpy()
        else:
            r_["nd_cut"] = np.full(len(r_["t"]), np.nan)

    def _pick(self, part, r):
        a, t = self.a, part["t"]
        if len(t) == 0:
            return np.zeros(0, bool)
        pad = pd.Timedelta(seconds=a.cvi_dt)
        p = part["pos"]
        return ((t >= r.t_start - pad) & (t <= r.t_end + pad)
                & (p["alt"].to_numpy() <= r.cloud_base + a.max_above_base)
                & (_km(r.lat, r.lon, p["lat"].to_numpy(), p["lon"].to_numpy()) <= a.cvi_dist))

    def for_pass(self, r):
        """(spectrum, extra fields) for one cloud pass, or None when it lacks CVI or interstitial seconds."""
        a = self.a
        R, I = self.parts["res"], self.parts["int"]
        sr, si = self._pick(R, r), self._pick(I, r)
        need_int = a.cvi_component in ("total", "interstitial")
        need_res = a.cvi_component in ("total", "residual")
        if (need_res and sr.sum() < a.min_cvi) or (need_int and si.sum() < a.min_cvi):
            return None
        nan = float("nan")
        with warnings.catch_warnings():                 # all-NaN FIMS bins (edges) give NaN, not a warning
            warnings.simplefilter("ignore", RuntimeWarning)
            spec_r = np.nanmean(R["X"][sr], axis=0) if sr.sum() >= a.min_cvi else np.full(len(self.dnm), np.nan)
            spec_i = np.nanmean(I["X"][si], axis=0) if si.sum() >= a.min_cvi else np.full(len(self.dnm), np.nan)
        spec = {"total": spec_r + spec_i, "residual": spec_r, "interstitial": spec_i}[a.cvi_component]
        tot = lambda s: float(cumulative_above(np.nan_to_num(s)[None, :], self.dnm, np.array([self.dnm.min()]), None)[0][0]) \
            if np.isfinite(s).any() else nan          # noqa: E731  (an empty edge bin, e.g. the wing UHSAS's lowest, counts as 0)
        t_all = (R["t"][sr] if need_res else R["t"][:0]).append(I["t"][si] if need_int else I["t"][:0])
        p_all = pd.concat([R["pos"][sr] if need_res else R["pos"][:0], I["pos"][si] if need_int else I["pos"][:0]])
        dt = lambda tt: float(np.median(np.abs((tt - r.time).total_seconds()))) if len(tt) else nan   # noqa: E731
        _w = warnings.catch_warnings()
        _w.__enter__()
        warnings.simplefilter("ignore", RuntimeWarning)   # unknown cut / EF (ACTIVATE) -> all-NaN medians are expected
        extra = {"n_aer_s": int(len(t_all)), "aer_alt": float(np.nanmedian(p_all["alt"])),
                 "aer_dt_s": dt(t_all),
                 "aer_dist_km": float(np.nanmedian(_km(r.lat, r.lon, p_all["lat"].to_numpy(), p_all["lon"].to_numpy()))),
                 "n_res_s": float(sr.sum()), "n_int_s": float(si.sum()),
                 "res_dt_s": dt(R["t"][sr]), "int_dt_s": dt(I["t"][si]),
                 "cvi_ef": float(np.nanmedian(R["ef"][sr])), "cvi_cut_um": float(np.nanmedian(R["cut"][sr])),
                 "N_res": tot(spec_r), "N_int": tot(spec_i),
                 "Nd_above_cut": float(np.nanmean(R["nd_cut"][sr])) if np.isfinite(R["nd_cut"][sr]).any() else nan,
                 "N_res_cpc": float(np.nanmean(R["cpc"][sr])) if np.isfinite(R["cpc"][sr]).any() else nan,
                 "_spec_res": spec_r, "_spec_int": spec_i}
        _w.__exit__(None, None, None)
        return spec, extra

    @staticmethod
    def summary(d):
        def rat(x, y):
            ok = np.isfinite(x) & np.isfinite(y) & (y > 0) & (x > 0)
            if ok.sum() < 3:
                return "n/a"
            q = x[ok] / y[ok]
            rho = pd.Series(x[ok]).corr(pd.Series(y[ok]), method="spearman")
            return f"median {np.median(q):.2f} (IQR {np.percentile(q, 25):.2f}-{np.percentile(q, 75):.2f}), Spearman {rho:.2f}, {ok.sum()} passes"
        g = lambda k: d[k].to_numpy(float)   # noqa: E731
        print("CVI closure (1 = each droplet above the cut leaves one residual particle in the FIMS range):")
        print(f"  FIMS residual / droplets above cut: {rat(g('N_res'), g('Nd_above_cut'))}")
        print(f"  2nd count (G-1 CPC/EF; NCAR CONCUD) / droplets above cut: {rat(g('N_res_cpc'), g('Nd_above_cut'))}")
        print(f"  droplets above cut / pass CDNC:     {rat(g('Nd_above_cut'), g('Nd'))}")
        print(f"  residual / total (res + int):       {rat(g('N_res'), g('N_res') + np.nan_to_num(g('N_int')))}")

def _ncar_series(folder, names):
    """1-Hz series of RAF scalar variables (missing -> NaN), all flights, indexed by second."""
    from ncar_reader import files_in, _1hz
    parts = []
    for f in files_in(folder):
        with xr.open_dataset(f) as ds:
            t = pd.DatetimeIndex(ds["Time"].values).floor("s")
            parts.append(pd.DataFrame({n: (_1hz(ds[n]) if n in ds else np.full(len(t), np.nan)) for n in names}, index=t))
    s = pd.concat(parts).sort_index()
    return s[~s.index.duplicated()]


class NCARCVIPairing(CVIPairing):
    """NSF/NCAR GV/C-130 CVI (RAF LRT files, e.g. SOCRATES): UHSAS behind the CVI (CUHSAS_CVIU) / CVCFACT as the
    residuals; the wing UHSAS in cloud as the interstitial; the CVI inlet in total mode (CVINLET == 1) in cloud
    is the total directly and is used as residual + interstitial would be (stored with the interstitial
    seconds' count left at 0). Cut size = 2 x CVRAD. Second residual count for the closure: CONCUD (NCAR's
    "UHSAS CVI Drop Concentration")."""

    def __init__(self, a, c, read_cloud_unused=None, *_):
        from ncar_reader import read_aerosol_ncar, read_cloud_ncar
        self.a = a
        st = _ncar_series(a.aerosol_dir, ["CVINLET", "CVIFLAG", "CVCFACT", "CVRAD", "UFLAG_CVIU", "CONCUD", "CONCU_CVIU"])
        ok = st["CONCUD"].gt(0) & st["CONCU_CVIU"].gt(0) & st["CVCFACT"].gt(0)
        if ok.sum() > 30:
            print(f"CVI (NCAR): CONCU_CVIU / CONCUD median {np.median(st.CONCU_CVIU[ok] / st.CONCUD[ok]):.1f} vs CVCFACT "
                  f"median {st.CVCFACT[ok].median():.1f} (equal: CONCUD = CONCU_CVIU / CVCFACT)")
        Rx, Rm, dnm = read_aerosol_ncar(a.aerosol_dir, cloud=None, probe="uhsas", var="CUHSAS_CVIU")
        Ix, Im, dni = read_aerosol_ncar(a.aerosol_dir, cloud=None, probe="uhsas", var=a.ncar_aerosol_var, exclude=("CVI",))
        if len(dni) != len(dnm) or not np.allclose(dni, dnm, rtol=0.02):
            Ix = pd.DataFrame([np.interp(np.log10(dnm), np.log10(dni), r, left=np.nan, right=np.nan) for r in Ix.to_numpy()],
                              index=Ix.index)
        self.dnm = dnm
        for X in (Rx, Ix):
            X.index = X.index.floor("s")
        Rx, Ix = Rx[~Rx.index.duplicated()], Ix[~Ix.index.duplicated()]

        ic = (c["Nd"] >= a.min_nd) & (c["LWC"] >= a.min_lwc)
        ic.index = ic.index.floor("s")
        ic = ic[~ic.index.duplicated()].astype(float)
        incl = lambda idx: np.all([ic.reindex(idx + pd.Timedelta(seconds=k)).fillna(0.0).to_numpy() > 0   # noqa: E731
                                   for k in range(-a.cvi_cloud_pad, a.cvi_cloud_pad + 1)], axis=0)
        inlet = st["CVINLET"].round()
        brk = (inlet.diff() != 0) | (st.index.to_series().diff().dt.total_seconds() != 1)
        age = inlet.groupby(brk.cumsum().to_numpy()).cumcount().to_numpy()
        steady = pd.Series(age >= a.cvi_settle, index=st.index)
        ef = st["CVCFACT"]
        res_ok = ((inlet == 0) & (st["CVIFLAG"] == 1) & (st["UFLAG_CVIU"] == 1) & steady
                  & (ef >= a.cvi_ef_min) & (ef <= a.cvi_ef_max))
        tot_ok = (inlet == 1) & steady
        pos = c[["alt", "lat", "lon"]].copy()
        pos.index = pos.index.floor("s")
        pos = pos[~pos.index.duplicated()]
        big = dnm >= 100
        self.parts = {}
        tr = Rx.index[incl(Rx.index) & res_ok.reindex(Rx.index).fillna(False).to_numpy(bool)]
        X = Rx.reindex(tr).to_numpy() / ef.reindex(tr).to_numpy()[:, None]
        g = np.isfinite(X).any(axis=1) & ~(X[:, big] > a.max_dndlogdp).any(axis=1)
        tr, X = tr[g], X[g]
        self.parts["res"] = {"t": tr, "X": X, "pos": pos.reindex(tr), "ef": ef.reindex(tr).to_numpy(),
                             "cut": 2.0 * st["CVRAD"].reindex(tr).to_numpy(), "cpc": st["CONCUD"].reindex(tr).to_numpy()}
        ti = Ix.index[incl(Ix.index)]
        XI = Ix.reindex(ti).to_numpy()
        g = np.isfinite(XI).any(axis=1) & ~(XI[:, big] > a.max_dndlogdp).any(axis=1)
        self.parts["int"] = {"t": ti[g], "X": XI[g], "pos": pos.reindex(ti[g])}
        tt = Rx.index[incl(Rx.index) & tot_ok.reindex(Rx.index).fillna(False).to_numpy(bool)]
        self.n_total_mode = len(tt)
        r_, i_ = self.parts["res"], self.parts["int"]
        self.cut = float(np.nanmedian(r_["cut"])) if len(r_["t"]) else np.nan
        print(f"CVI pairing (NCAR): {len(r_['t'])} residual s (CVINLET 0, CVIFLAG 1, UFLAG ok, in cloud; median EF "
              f"{np.nanmedian(r_['ef']) if len(r_['t']) else np.nan:.1f}, cut diameter {self.cut:.1f} um), "
              f"{len(i_['t'])} in-cloud wing-UHSAS s (interstitial), {self.n_total_mode} in-cloud s in total mode (not used)")
        if np.isfinite(self.cut):
            cc = read_cloud_ncar(a.cloud_dir, self.cut, a.nd_dmax, probe=a.ncar_cloud_probe, var=a.ncar_cloud_var)
            cc.index = cc.index.floor("s")
            cc = cc[~cc.index.duplicated()]
            r_["nd_cut"] = cc["Nd"].reindex(r_["t"]).to_numpy()
        else:
            r_["nd_cut"] = np.full(len(r_["t"]), np.nan)


class ActivateCVIPairing(CVIPairing):
    """NASA ACTIVATE (HU-25 Falcon, LARGE): the LAS (94-3490 nm, dry) sits on a sampling line switched between the
    isokinetic inlet and a Brechtel 1204 CVI (LAS header; InletFlag_LARGE: 0 = all instruments on the isokinetic
    inlet, 1 = some on the CVI). Checked 2026-12-10: with InletFlag 1 in clear air the LAS reads a median of
    14 cm-3 against 369 on the isokinetic inlet, so it does switch; the SMPS (3-94 nm) is not on the switched line,
    so both spectra here are LAS only and N(>D) starts at ~94 nm.

        residual     = LAS while InletFlag == 1, in cloud, / --activate-cvi-ef
        interstitial = LAS while InletFlag == 0, in cloud

    No enhancement factor is distributed. In cloud, LAS(>94 nm) on the CVI / FCDP Nd had a median of 1.24
    (30-s medians, IQR 0.67-2.57), i.e. the file already looks EF-corrected, so --activate-cvi-ef defaults to 1;
    the closure printed at the end is the check. The CVI cut size is not in the files: give --cvi-cut-um to
    compare residuals with FCDP droplets above the cut; without it Nd_above_cut is all FCDP droplets (3-50 um).
    Concentrations are taken to ambient by dividing by stdPT (as activate_reader), unless --activate-stp.
    """

    def __init__(self, a, c, *_):
        from activate_reader import latest, _edges, read_cloud_activate
        from icartt import read_ict, read_header
        self.a = a
        mdir = a.merge_dir or os.path.join(os.path.dirname(os.path.normpath(a.cloud_dir)), "merge")
        las = latest(a.aerosol_dir, "ACTIVATE-LARGE-LAS_HU25_*.ict")
        inl = {**latest(a.aerosol_dir, "ACTIVATE-LARGE-INLETFLAG_HU25_*.ict"),
               **latest(a.aerosol_dir, "ACTIVATE-LARGE-InletFlag_HU25_*.ict")}
        X_parts, F_parts, dnm, n_noflag = [], [], None, 0
        for flight, f in las.items():
            if flight not in inl:
                n_noflag += 1
                continue
            _, h = read_header(f)
            lo, up = _edges(h, "Lower Bounds:", "Upper Bounds:")
            d = np.sqrt(lo * up)
            if dnm is None:
                dnm = d
            elif len(d) != len(dnm) or not np.allclose(d, dnm, rtol=0.01):
                print(f"  ACTIVATE CVI: {flight} has a different LAS grid, skipped")
                continue
            L = read_ict(f)
            cols = [k for k in L.columns if k.startswith("LAS_Bin")]
            v = np.array(L[cols].to_numpy(float), copy=True)
            if not a.activate_stp:
                v = v / L["stdPT"].to_numpy(float)[:, None]
            X = pd.DataFrame(v, index=L.index.floor("s"))
            fl = read_ict(inl[flight]).iloc[:, 1]
            fl.index = fl.index.floor("s")
            X_parts.append(X[~X.index.duplicated()])
            F_parts.append(fl[~fl.index.duplicated()])
        if dnm is None:
            sys.exit("ACTIVATE CVI: no flight has both a LAS and an InletFlag file.")
        X = pd.concat(X_parts).sort_index()
        X = X[~X.index.duplicated()]
        flag = pd.concat(F_parts).sort_index()
        flag = flag[~flag.index.duplicated()].reindex(X.index)
        self.dnm = dnm

        ic = (c["Nd"] >= a.min_nd) & (c["LWC"] >= a.min_lwc)
        ic.index = ic.index.floor("s")
        ic = ic[~ic.index.duplicated()].astype(float)
        incl = np.all([ic.reindex(X.index + pd.Timedelta(seconds=k)).fillna(0.0).to_numpy() > 0
                       for k in range(-a.cvi_cloud_pad, a.cvi_cloud_pad + 1)], axis=0)
        code = flag.fillna(-9)
        brk = (code.diff() != 0) | (X.index.to_series().diff().dt.total_seconds() != 1)
        age = code.groupby(brk.cumsum().to_numpy()).cumcount().to_numpy()
        steady = age >= a.cvi_settle
        res = incl & steady & (flag == 1).to_numpy()
        itl = incl & steady & (flag == 0).to_numpy()

        pos = c[["alt", "lat", "lon"]].copy()
        pos.index = pos.index.floor("s")
        pos = pos[~pos.index.duplicated()]
        big = dnm >= 100
        ef = float(a.activate_cvi_ef)
        cut = float(a.cvi_cut_um) if a.cvi_cut_um else np.nan
        self.parts = {}
        for key, m, scale in (("res", res, ef), ("int", itl, 1.0)):
            t = X.index[m]
            V = X.to_numpy()[m] / scale
            good = np.isfinite(V).any(axis=1) & ~(V[:, big] > a.max_dndlogdp).any(axis=1)
            t, V = t[good], V[good]
            part = {"t": t, "X": V, "pos": pos.reindex(t)}
            if key == "res":
                part.update(ef=np.full(len(t), ef), cut=np.full(len(t), cut), cpc=np.full(len(t), np.nan))
            self.parts[key] = part
        r_, i_ = self.parts["res"], self.parts["int"]
        allx = np.vstack([r_["X"], i_["X"]])
        fin = np.isfinite(allx).mean(axis=0) if len(allx) else np.ones(len(dnm))
        keep = fin >= a.cvi_min_bin_cover
        if (~keep).any():
            print(f"CVI pairing (ACTIVATE): dropped LAS bins {np.round(dnm[~keep]).astype(int).tolist()} nm "
                  f"(finite in < {a.cvi_min_bin_cover:.0%} of in-cloud seconds)")
            self.dnm = dnm[keep]
            for part in (r_, i_):
                part["X"] = part["X"][:, keep]
        self.cut = cut
        print(f"CVI pairing (ACTIVATE): {len(las)} LAS flights, {n_noflag} without InletFlag skipped; "
              f"{len(r_['t'])} residual s (InletFlag 1, in cloud, steady >= {a.cvi_settle} s; / EF {ef:g}), "
              f"{len(i_['t'])} interstitial s (InletFlag 0, in cloud); LAS {self.dnm.min():.0f}-{self.dnm.max():.0f} nm, "
              f"{'ambient' if not a.activate_stp else 'STP'}; CVI cut "
              + (f"{cut:g} um (given)" if np.isfinite(cut) else "unknown -> Nd_above_cut = all FCDP droplets"))
        cc = read_cloud_activate(a.cloud_dir, cut if np.isfinite(cut) else a.nd_dmin, a.nd_dmax, mdir)
        cc.index = cc.index.floor("s")
        cc = cc[~cc.index.duplicated()]
        r_["nd_cut"] = cc["Nd"].reindex(r_["t"]).to_numpy()

