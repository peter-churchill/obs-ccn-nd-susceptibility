#!/usr/bin/env python
"""Where Cloudnet droplet number goes wrong, profile by profile, and what a corrected Nd does to closure.

CloudnetPy's der product (Frisch et al. 2002, scaled) computes for every liquid layer
    N_scaled  ∝  (LWP / ∫ √Z dh)²
with LWP the WHOLE-PROFILE microwave LWP and ∫ √Z dh over the layer's pixels the RADAR saw (cloudnetpy
products/der.py, append_der; same in 1.92 and 1.98). Hence
  * multi-layer liquid: every layer gets the full LWP           -> Nd too high in each layer;
  * liquid the radar misses (lidar-only top/base, thin layers)  -> ∫√Z too small for that LWP -> Nd too high;
  * drizzle inside the layer: Z grows with r^6                  -> ∫√Z too large -> Nd too low;
  * LWP noise enters squared, and so does the LWP SOURCE: on days without a radiometer (e.g. Hyytiala Apr-Nov 2022)
    Cloudnet takes LWP from the RPG-FMCW-94 radar's single 89 GHz passive channel, which reads far too high
    (Hyytiala 2022 median LWP 218 g m-2 vs 25-50 in other years) -> Nd up by an order of magnitude or more.
Because N ∝ L², the first two can be CORRECTED, not only screened:
    N_corr = N_scaled · (L_cov / LWP)²,  L_cov = ∫ lwc dh over the lowest liquid layer's radar-covered pixels,
with lwc from the Cloudnet lwc-scaled-adiabatic product (which shares out the MWR LWP over all liquid pixels).
Z is recovered exactly from the unscaled der (fixed N0 = 200e6 m-3, sigma_x = 0.35):
    Z = N0 · (2 r_mm / exp(-0.5 sigma_x²))^6     [mm6 m-3]
The `profiles` stage checks this by re-computing N_scaled from Z and LWP for every profile (should match ~1).

Stages
  profiles  der + lwc daily files -> one row per 30-s profile: <out>/<site>_profiles.csv.gz
  compare   hourly Nd under several variants, matched to an existing hourly build (CCN, N_tot), summary table,
            figure, and (--write-builds) one build file per variant in the cloudnet_build.py layout, so
            `arm_ena_nd_pnsd.py quicklook` and site_review.py run on it unchanged.

Variants (all with the build's screens: >= 3 reliable pixels, no drops+ice / rain-in-profile pixel, base <= 2500 m,
N in 1-3000 cm-3)
  build      as cloudnet_build.py now: median over all reliable pixels of the profile (all layers)
  mwr        build, only days whose lwc file lists a microwave radiometer (MWR_NAMES) as a source
  lowest     mwr, lowest liquid layer only
  corrected  lowest, N · (L_cov / LWP)²
  corr_nodz  corrected, and max Z in the layer < --drizzle-dbz (default -20 dBZ)
  full       corr_nodz, and LWP >= --min-lwp (40 g m-2) and radar coverage of the layer >= --min-cov (0.8)

Example (laptop or Arrhenius; the profiles stage is the slow one, ~0.2 s per day per core)
  python cloudnet_nd_diagnostics.py profiles --site hyytiala --der-dir data/cloudnet/hyytiala/der \
         --lwc-dir data/cloudnet/hyytiala/lwc --jobs 4
  python cloudnet_nd_diagnostics.py compare --site hyytiala --build results/hyytiala/hyytiala_cloudnet.nc --write-builds
Output folder: results/cloudnet_nd_diag/ (outside the SOURCES patterns, so nothing is picked up by accident).
"""
import argparse
import glob
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from multiprocessing import get_context

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cloudnet_build import _n_scale  # noqa: E402

OUT = "results/cloudnet_nd_diag"
N0, SIGMA_X = 200e6, 0.35                     # CloudnetPy der fixed parameters
VAR_X = SIGMA_X ** 2
RHO_W = 1000.0
VARIANTS = ["build", "mwr", "lowest", "corrected", "corr_nodz", "full"]
MWR_NAMES = ("HATPRO", "Radiometrics", "MP-3000", "MWR", "HUMPRO", "Microwave radiometer")


def _runs(mask, max_gap=1):
    """Contiguous runs of True along height, joining gaps of <= max_gap gates; list of index arrays."""
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return []
    cut = np.flatnonzero(np.diff(idx) > max_gap + 1) + 1
    return [np.arange(s[0], s[-1] + 1) for s in np.split(idx, cut)]


def _n_from_z(z_lin, lwp, dh):
    """N_scaled (m-3) exactly as cloudnetpy der.py: one layer, Z linear (mm6 m-3), lwp kg m-2, dh m."""
    integral = np.sum(np.sqrt(z_lin)) * dh[0]
    der_s = 1e-3 * z_lin ** (1 / 6) / (2 * lwp ** (1 / 3)) * (np.pi * RHO_W / 6) ** (1 / 3) \
        * integral ** (1 / 3) * np.exp(-2 * VAR_X)
    return float(np.median(z_lin / ((2 * der_s) / np.exp(-0.5 * VAR_X)) ** 6))


def one_day(job):
    der_f, lwc_dir = job
    date = os.path.basename(der_f)[:8]
    lw = sorted(glob.glob(os.path.join(lwc_dir, f"{date}_*lwc*.nc")))
    if not lw:
        return None, f"{date}: no lwc file"
    try:
        with xr.open_dataset(der_f) as d, xr.open_dataset(lw[0]) as w:
            N = d["N_scaled"].values.astype(float)
            st = d["der_retrieval_status"].values
            N = N / _n_scale(N, st, d["N_scaled"].attrs.get("units", ""))
            r = d["der"].values.astype(float)
            alt = float(np.nanmean(d["altitude"].values))
            h = d["height"].values.astype(float) - alt
            t = pd.DatetimeIndex(d["time"].values)
            if w.sizes["height"] != d.sizes["height"]:
                return None, f"{date}: lwc and der heights differ"
            wt = pd.DatetimeIndex(w["time"].values)
            if len(wt) == len(t) and (np.abs((wt - t).total_seconds()) < 1).all():
                take = np.arange(len(t))
            else:
                take = wt.get_indexer(t, method="nearest", tolerance=pd.Timedelta("20s"))
            ok_t = take >= 0
            take = np.where(ok_t, take, 0)
            lwc = w["lwc"].values.astype(float)[take]
            lst = w["lwc_retrieval_status"].values[take]
            lwp = w["lwp"].values.astype(float)[take]
            lwp_err = w["lwp_error"].values.astype(float)[take] if "lwp_error" in w else np.full(len(t), np.nan)
            src = str(w.attrs.get("source", ""))
            mwr = any(m.lower() in src.lower() for m in MWR_NAMES)
            lwc[~ok_t], lwp[~ok_t] = np.nan, np.nan
    except (OSError, KeyError, ValueError) as e:
        return None, f"{date}: {e}"

    dh = np.diff(h, prepend=0.0)                                       # cloudnetpy path_lengths_from_ground
    z_lin = N0 * (2 * r * 1e3 / np.exp(-0.5 * VAR_X)) ** 6             # mm6 m-3, from the unscaled der
    retr = (st >= 1) & (st <= 3) & np.isfinite(N) & (N > 0)
    liq = (np.isfinite(lwc) & (lwc > 0)) | retr
    rows = []
    for i in np.flatnonzero(retr.any(axis=1)):
        layers = _runs(liq[i])
        low = next((L for L in layers if retr[i, L].any()), None)      # lowest liquid layer with a retrieval
        if low is None:
            continue
        ok1 = (st[i, low] == 1) & np.isfinite(N[i, low])
        allok = (st[i] == 1) & np.isfinite(N[i])
        cov = retr[i, low]
        lw_i = np.where(np.isfinite(lwc[i]), lwc[i], 0.0)
        L_low = float(np.sum(lw_i[low] * dh[low]))
        L_cov = float(np.sum(lw_i[low][cov] * dh[low][cov]))
        zl = z_lin[i, low][cov & np.isfinite(z_lin[i, low])]
        n_rec = _n_from_z(zl, lwp[i], dh[low][cov]) / 1e6 if (zl.size and lwp[i] > 0) else np.nan
        rows.append((
            t[i], len(layers), h[low[0]], h[low[-1]], len(low), int(ok1.sum()), int(cov.sum()),
            float(np.nanmedian(N[i, low][ok1])) if ok1.any() else np.nan,
            float(np.nanmedian(N[i][allok])) if allok.any() else np.nan,
            int(allok.sum()), float(h[allok].min()) if allok.any() else np.nan,
            float(h[allok].max()) if allok.any() else np.nan,
            bool(((st[i] == 2) | (st[i] == 3)).any()), bool((st[i] == 4).any()),
            bool((lst[i] == 6).any()), bool(np.isin(lst[i, low], (2, 3)).any()),
            lwp[i] * 1e3, lwp_err[i] * 1e3, L_low * 1e3, L_cov * 1e3,
            float(np.nansum(lw_i * dh)) * 1e3,
            10 * np.log10(zl.max()) if zl.size else np.nan, n_rec, mwr,
        ))
    cols = ["time", "n_layers", "base", "top", "n_liq", "n_ok", "n_cov", "N_low", "N_prof", "n_ok_prof",
            "base_prof", "top_prof", "bad_prof", "ice_prof", "rain_lwc", "radar_miss",
            "lwp", "lwp_err", "L_low", "L_cov", "L_tot_lwc", "zmax_dbz", "N_rec", "mwr"]
    return pd.DataFrame(rows, columns=cols), None


def stage_profiles(a):
    files = sorted(glob.glob(os.path.join(a.der_dir, f"{a.pattern}*_der.nc")))
    if a.limit:
        files = files[:: max(1, len(files) // a.limit)][: a.limit]
    print(f"{a.site}: {len(files)} der days")
    parts, msgs = [], []
    todo = list(files)
    for attempt in range(3):                       # a worker that crashes (bad file) breaks the pool; redo the rest
        if not todo:
            break
        workers = a.jobs if attempt == 0 else 1
        done = set()
        try:
            with ProcessPoolExecutor(workers, mp_context=get_context("fork")) as ex:
                futs = {ex.submit(one_day, (f, a.lwc_dir)): f for f in todo}
                for k, fu in enumerate(as_completed(futs)):
                    df, msg = fu.result()
                    done.add(futs[fu])
                    if df is not None and len(df):
                        parts.append(df)
                    if msg:
                        msgs.append(msg)
                    if (k + 1) % 200 == 0:
                        print(f"  {k + 1}/{len(todo)} days", flush=True)
        except BrokenProcessPool:
            left = [f for f in todo if f not in done]
            print(f"  a worker crashed; {len(left)} days left, retrying one at a time", flush=True)
            if attempt == 1:                       # one at a time: the first unfinished day is the bad one
                bad = left[0]
                msgs.append(f"{os.path.basename(bad)[:8]}: crashed the reader, skipped ({bad})")
                left = left[1:]
            todo = left
            continue
        todo = []
    if todo:                                       # still crashing after the retries: skip the rest one by one
        for f in todo:
            try:
                with ProcessPoolExecutor(1, mp_context=get_context("fork")) as ex:
                    df, msg = ex.submit(one_day, (f, a.lwc_dir)).result()
                if df is not None and len(df):
                    parts.append(df)
                if msg:
                    msgs.append(msg)
            except BrokenProcessPool:
                msgs.append(f"{os.path.basename(f)[:8]}: crashed the reader, skipped ({f})")
    for m in [m for m in msgs if "crashed" in m] + [m for m in msgs if "crashed" not in m][:10]:
        print("  skip", m)
    if len(msgs) > 10:
        print(f"  ... {len(msgs)} days skipped in all")
    if not parts:
        sys.exit("no profiles")
    p = pd.concat(parts, ignore_index=True).sort_values("time").reset_index(drop=True)
    os.makedirs(a.out, exist_ok=True)
    tag = "" if a.pattern == "" else "_" + a.pattern
    fn = os.path.join(a.out, f"{a.site}_profiles{tag}.csv.gz")
    p.to_csv(fn, index=False)
    single = (p.n_layers == 1) & (p.n_cov == p.n_liq) & np.isfinite(p.N_rec)
    q = (p.N_rec / p.N_low)[single & (p.n_ok == p.n_cov)]
    print(f"wrote {fn}: {len(p)} profiles")
    print(f"check, N re-computed from Z and LWP / N_scaled (single layer, full coverage, n={q.size}): "
          f"median {q.median():.3f}, within 5% in {100 * (np.abs(q - 1) < 0.05).mean():.0f}%")
    print(f"check, sum of lwc over height / MWR LWP: median {np.nanmedian(p.L_tot_lwc / p.lwp):.3f}")
    print(f"profiles on days without a radiometer in the lwc sources: {100 * (~p.mwr).mean():.0f}%")


def hourly(p, var, a):
    """Hourly mean Nd, cloud_frac, base, top for one variant (profile screens as cloudnet_build.py)."""
    if var == "build":
        n, base, top = p.N_prof, p.base_prof, p.top_prof
        keep = (p.n_ok_prof >= 3) & ~p.bad_prof
    elif var == "mwr":
        n, base, top = p.N_prof, p.base_prof, p.top_prof
        keep = (p.n_ok_prof >= 3) & ~p.bad_prof & p.mwr
    else:
        n, base, top = p.N_low, p.base, p.top
        keep = (p.n_ok >= 3) & ~p.bad_prof & p.mwr
        if var != "lowest":
            n = n * (p.L_cov / p.lwp) ** 2
            keep &= p.lwp > 0
        if var in ("corr_nodz", "full"):
            keep &= p.zmax_dbz < a.drizzle_dbz
        if var == "full":
            keep &= (p.lwp >= a.min_lwp) & (p.n_cov / p.n_liq >= a.min_cov)
    keep &= (base <= 2500) & (n >= 1) & (n <= 3000)
    dt = np.median(np.diff(p.time.values[:2000]).astype("timedelta64[s]").astype(float))
    per_hour = 3600.0 / (dt if 0 < dt < 120 else 30.0)
    g = pd.DataFrame({"N": n, "base": base, "top": top})[keep.values].groupby(p.time[keep].dt.floor("h").values)
    return pd.DataFrame({"CDNC": g.N.mean(), "cloud_frac": g.N.size() / per_hour,
                         "cloud_base_height": g.base.median(), "cloud_top_height": g.top.median()})


def stage_compare(a):
    fs = sorted(glob.glob(os.path.join(a.out, f"{a.site}_profiles*.csv.gz")))
    if not fs:
        sys.exit(f"no {a.site}_profiles*.csv.gz in {a.out}")
    p = pd.concat([pd.read_csv(f, parse_dates=["time"]) for f in fs], ignore_index=True)
    p = p.drop_duplicates("time").sort_values("time").reset_index(drop=True)
    b = xr.open_dataset(a.build).load()
    bt = pd.DatetimeIndex(b.time.values)
    d = b["diameter"].values
    i100 = int(np.argmin(np.abs(d - 100)))
    n100 = pd.Series(b["CCN"].values[:, i100], index=bt)
    ntot = pd.Series(b["N_tot"].values, index=bt) if "N_tot" in b else None
    print(f"{a.site}: {len(p)} profiles; build {a.build}: {len(bt)} h, N100 at {d[i100]:.0f} nm")

    # what the corrections are, per profile (screens as the build, lowest layer)
    base_ok = (p.n_ok >= 3) & ~p.bad_prof & (p.base <= 2500) & (p.lwp > 0)
    q = p[base_ok]
    fac = (q.L_cov / q.lwp) ** 2
    print(f"profiles passing the build screens: {len(q)}")
    print(f"  LWP not from a radiometer:          {100 * (~q.mwr).mean():.0f}%  "
          f"(median LWP {q.lwp[~q.mwr].median():.0f} vs {q.lwp[q.mwr].median():.0f} g m-2, "
          f"median N {q.N_low[~q.mwr].median():.0f} vs {q.N_low[q.mwr].median():.0f} cm-3)")
    q = q[q.mwr]
    print(f"  of the {len(q)} with a radiometer:")
    print(f"  multi-layer liquid:                 {100 * (q.n_layers > 1).mean():.0f}%")
    print(f"  radar misses part of lowest layer:  {100 * (q.n_cov < q.n_liq).mean():.0f}%  "
          f"(median coverage {np.median(q.n_cov / q.n_liq):.2f})")
    print(f"  drizzle (max Z >= {a.drizzle_dbz:g} dBZ):       {100 * (q.zmax_dbz >= a.drizzle_dbz).mean():.0f}%")
    print(f"  LWP < {a.min_lwp:g} g m-2:                 {100 * (q.lwp < a.min_lwp).mean():.0f}%")
    print(f"  correction factor (L_cov/LWP)^2:    median {fac.median():.2f}, "
          f"quartiles {fac.quantile(.25):.2f}-{fac.quantile(.75):.2f}")

    rows, hrs, by_year = [], {}, {}
    for v in VARIANTS:
        hv = hourly(p, v, a)
        hv = hv[(hv.cloud_frac >= a.min_cf) & (hv.cloud_base_height <= 2000) & (hv.cloud_top_height <= 3000)]
        j = hv.join(n100.rename("N100"), how="inner").dropna(subset=["N100"])
        j = j[j.N100 > 0]
        if ntot is not None:
            j = j.join(ntot.rename("N_tot"), how="left")
        hrs[v] = hv
        rat = j.CDNC / j.N100
        lx, ly = np.log10(j.N100), np.log10(j.CDNC)
        s100 = np.polyfit(lx, ly, 1)[0] if len(j) > 20 else np.nan
        r100 = np.corrcoef(lx, ly)[0, 1] if len(j) > 20 else np.nan
        rows.append(dict(variant=v, hours=len(j), Nd_median=j.CDNC.median(), Nd_over_N100=rat.median(),
                         pct_Nd_gt_Ntot=100 * (j.CDNC > j.N_tot).mean() if ntot is not None else np.nan,
                         S100_ols=s100, r100=r100))
        by_year[v] = rat.groupby(j.index.year).median()
    s = pd.DataFrame(rows).set_index("variant")
    pd.set_option("display.width", 160)
    print(f"\nhourly, cloud_frac >= {a.min_cf}, base <= 2000 m, top <= 3000 m, matched to the build's aerosol")
    print(s.round(3).to_string())
    yy = pd.DataFrame(by_year).round(2)
    yy["n_build_h"] = hrs["build"].index.year.value_counts().reindex(yy.index)
    print("\nmedian Nd / N100 by year\n" + yy.to_string())
    s.to_csv(os.path.join(a.out, f"{a.site}_variants.csv"))

    if s.hours.max() >= 20:
        _figure(a, q, hrs, n100, s, yy)
    else:
        print("too few matched hours for the figure")
    if a.write_builds:
        for v in VARIANTS[1:]:
            hv = hrs[v].reindex(bt)
            o = b.copy()
            for c in ["CDNC", "cloud_frac", "cloud_base_height", "cloud_top_height"]:
                o[c] = ("time", hv[c].values.astype("float64"))
            o.attrs["nd_variant"] = f"cloudnet_nd_diagnostics.py {v}"
            fn = os.path.join(a.out, f"{a.site}_nddiag_{v}.nc")
            o.to_netcdf(fn)
            print("wrote", fn, f"({int(np.isfinite(hv.CDNC).sum())} h with Nd)")


def _figure(a, q, hrs, n100, s, yy):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = dict(zip(VARIANTS, plt.cm.viridis(np.linspace(0, 0.9, len(VARIANTS)))))
    cols["build"] = "0.2"
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8), constrained_layout=True)
    fac = np.log10((q.L_cov / q.lwp) ** 2)
    ax[0].hist(fac[q.n_layers == 1], bins=np.linspace(-2, 0.5, 51), histtype="step", color="k",
               label=f"single layer ({(q.n_layers == 1).sum()})", density=True)
    ax[0].hist(fac[q.n_layers > 1], bins=np.linspace(-2, 0.5, 51), histtype="step", color="tab:orange",
               label=f"multi-layer ({(q.n_layers > 1).sum()})", density=True)
    ax[0].set_xlabel("log10 correction factor (L_cov / LWP)²")
    ax[0].set_ylabel("density")
    ax[0].set_title("a  per-profile correction", loc="left", fontsize=9)
    ax[0].legend(frameon=False, fontsize=7)
    bins = np.logspace(np.log10(max(n100[n100 > 0].quantile(.02), 1)), np.log10(n100.quantile(.98)), 12)
    for v in VARIANTS:
        j = hrs[v].join(n100.rename("N100"), how="inner").dropna()
        j = j[j.N100 > 0]
        k = pd.cut(j.N100, bins)
        m = j.groupby(k, observed=True).agg(x=("N100", "median"), y=("CDNC", "median"), n=("CDNC", "size"))
        m = m[m.n >= 10]
        ax[1].plot(m.x, m.y, "o-", ms=3, color=cols[v], label=f"{v} ({len(j)} h, S={s.loc[v, 'S100_ols']:.2f})")
    lim = [bins[0], bins[-1]]
    ax[1].plot(lim, lim, color="0.6", lw=0.8, ls="--")
    ax[1].set_xscale("log")
    ax[1].set_yscale("log")
    ax[1].set_xlabel("N(>100 nm), cm⁻³")
    ax[1].set_ylabel("Nd, cm⁻³ (bin median)")
    ax[1].set_title("b  Nd vs N100 by variant (1:1 dashed)", loc="left", fontsize=9)
    ax[1].legend(frameon=False, fontsize=6)
    for v in VARIANTS:
        ax[2].plot(yy.index, yy[v], "o-", ms=3, color=cols[v], label=v)
    ax[2].set_yscale("log")
    ax[2].axhline(1, color="0.6", lw=0.8)
    ax[2].set_xlabel("year")
    ax[2].set_ylabel("median Nd / N100")
    ax[2].set_title("c  closure by year", loc="left", fontsize=9)
    ax[2].legend(frameon=False, fontsize=6)
    fig.suptitle(f"{a.site}: Cloudnet Nd diagnostics", x=0.01, ha="left", fontsize=10)
    fn = os.path.join(a.out, f"{a.site}_nd_diagnostics.png")
    fig.savefig(fn, dpi=150)
    print("wrote", fn)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["profiles", "compare"])
    ap.add_argument("--site", required=True)
    ap.add_argument("--der-dir")
    ap.add_argument("--lwc-dir")
    ap.add_argument("--build", help="hourly build (.nc) with CCN and N_tot, for compare")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--jobs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    ap.add_argument("--pattern", default="", help="profiles: only der files starting with this (e.g. 2019), "
                    "written to <site>_profiles_<pattern>.csv.gz; compare reads all chunks")
    ap.add_argument("--limit", type=int, default=0, help="profiles: only this many days, spread over the record (test)")
    ap.add_argument("--min-cf", type=float, default=0.5)
    ap.add_argument("--drizzle-dbz", type=float, default=-20.0)
    ap.add_argument("--min-lwp", type=float, default=40.0, help="g m-2")
    ap.add_argument("--min-cov", type=float, default=0.8)
    ap.add_argument("--write-builds", action="store_true")
    a = ap.parse_args()
    if a.stage == "profiles":
        if not (a.der_dir and a.lwc_dir):
            ap.error("profiles needs --der-dir and --lwc-dir")
        stage_profiles(a)
    else:
        if not a.build:
            ap.error("compare needs --build")
        stage_compare(a)


if __name__ == "__main__":
    main()
