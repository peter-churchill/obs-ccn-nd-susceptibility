#!/usr/bin/env python
"""Two aerosol records under the same NDROP hours (ENA: SMPS 2022-26 and UHSAS 2014-23): are they consistent, does
the choice change S(D), and can they be stitched into one longer record?

    python aerosol_overlap.py                                   # ENA defaults
    python aerosol_overlap.py --write-stitched                  # also write results/ena/ena_stitched.nc
    python aerosol_overlap.py --ref results/ena/ena_2022_2026_smps.nc --other results/ena/ena_2014_2023_uhsas.nc \
        --name ena --ndrop-dir data/ena/ndrop                   # + NDROP input datastreams per year

Both builds carry the same NDROP Nd on the hours they share, so on the overlap only the aerosol differs.
  1. N(>D) ratio reference/other per cutoff on shared hours: median, IQR, r of log10, by season.
  2. S(D) and delta(D) on exactly the shared hours with each record (95 % day-block CI): does the instrument matter?
  3. NDROP per year, each record: hours, median Nd, median Nd/N100, median LWP. With --ndrop-dir, the input
     datastreams named in the NDROP file attributes per year (version or input changes).
  4. --write-stitched: hourly N(>D) = reference where it exists, else other x ratio(D) (median ratio from the
     overlap); cutoffs below the other record's lowest diameter are dropped for every hour, so the stitched
     profile starts where both records are defined. Standard layout, so quicklook and site_review run on it.
Screens as in the synthesis: cloud_frac >= 0.5, Nd error/Nd <= 0.5, cloud base <= 2000 m, cloud top <= 3000 m.
Writes results/<name>/<name>_aerosol_overlap.png and .csv.
"""
import argparse
import glob
import os
import sys
from datetime import datetime, timezone
from types import SimpleNamespace

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from arm_ena_nd_pnsd import _base_mask, _ci, bootstrap_by_day, susceptibility_table  # noqa: E402

SEASON = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM", 6: "JJA", 7: "JJA", 8: "JJA",
          9: "SON", 10: "SON", 11: "SON"}


def read(path, min_cf):
    with xr.open_dataset(path) as ds:
        args = SimpleNamespace(max_rel_err=0.5, min_lwp=None, max_cloud_base=2000.0, max_cloud_top=3000.0,
                               max_sza=None, coupled_only=False, dz_coupled=150.0, file=path, latlon=None)
        base, cf, _ = _base_mask(ds, args)
        t = pd.DatetimeIndex(ds.time.values)
        keep = ~t.duplicated()
        out = dict(t=t[keep], ccn=ds["CCN"].values[keep], nd=ds["CDNC"].values[keep], cf=cf[keep],
                   ok=(base & (cf >= min_cf))[keep], diam=ds["diameter"].values,
                   lwp=(ds["lwp_meas"].values[keep] * 1000.0 if "lwp_meas" in ds else None),
                   ds=ds.load())
    return out


def profile_ci(t, ccn, nd, diam, n_boot):
    tab, dd = susceptibility_table(ccn, nd, diam)
    sb, db = bootstrap_by_day(t, ccn, nd, diam, n_boot)
    ci = np.array([_ci(sb[:, i]) for i in range(len(diam))])
    return tab, dd, ci, _ci(db)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", default="results/ena/ena_2022_2026_smps.nc", help="preferred record (SMPS)")
    ap.add_argument("--other", default="results/ena/ena_2014_2023_uhsas.nc", help="longer record (UHSAS)")
    ap.add_argument("--name", default="ena")
    ap.add_argument("--ndrop-dir", default=None)
    ap.add_argument("--min-cf", type=float, default=0.5)
    ap.add_argument("--n-boot", type=int, default=200)
    ap.add_argument("--write-stitched", action="store_true")
    a = ap.parse_args()
    out_dir = f"results/{a.name}"
    os.makedirs(out_dir, exist_ok=True)

    R, O = read(a.ref, a.min_cf), read(a.other, a.min_cf)
    diam = R["diam"]
    if not np.allclose(diam, O["diam"]):
        sys.exit("The two builds use different cutoff grids.")
    shared = R["t"].intersection(O["t"])
    ir, io = R["t"].get_indexer(shared), O["t"].get_indexer(shared)
    print(f"{a.ref}: {R['ok'].sum()} h pass the screens; {a.other}: {O['ok'].sum()} h")
    print(f"Shared hours (any): {len(shared)}  ({shared.min():%Y-%m} to {shared.max():%Y-%m})" if len(shared) else
          "No shared hours.")
    if len(shared) < 20:
        sys.exit("Too few shared hours.")
    same_nd = np.nanmedian(np.abs(R["nd"][ir] / O["nd"][io] - 1))
    print(f"  Nd on shared hours identical? median |ratio-1| = {same_nd:.3g}")

    # 1. N(>D) ratio on shared hours (aerosol only: no cloud screen needed, use every shared hour)
    cr, co = R["ccn"][ir], O["ccn"][io]
    with np.errstate(divide="ignore", invalid="ignore"):
        rat = cr / co
    good_o = np.isfinite(co).mean(axis=0) > 0.5
    dmin_o = diam[good_o].min()
    rows = []
    for i, d in enumerate(diam):
        x = rat[:, i]
        ok = np.isfinite(x) & (x > 0)
        if ok.sum() < 20 or d < dmin_o:
            continue
        lr, lo_ = np.log10(cr[ok, i]), np.log10(co[ok, i])
        rows.append(dict(D_nm=d, n=int(ok.sum()), ratio_median=np.median(x[ok]), ratio_q25=np.percentile(x[ok], 25),
                         ratio_q75=np.percentile(x[ok], 75), r_log=np.corrcoef(lr, lo_)[0, 1],
                         **{f"ratio_{s}": np.median(x[ok][np.array([SEASON[m] for m in shared.month])[ok] == s])
                            if (np.array([SEASON[m] for m in shared.month])[ok] == s).sum() >= 20 else np.nan
                            for s in ("DJF", "MAM", "JJA", "SON")}))
    rt = pd.DataFrame(rows)
    print("\n1. N(>D) reference / other on shared hours")
    with pd.option_context("display.float_format", "{:.2f}".format):
        print(rt[rt.D_nm.isin(rt.D_nm.iloc[::4])].to_string(index=False))

    # 2. S(D) on the shared, screened hours with each record
    sel = R["ok"][ir] & O["ok"][io]
    print(f"\n2. S(D) on the {sel.sum()} shared hours that pass the screens")
    keepD = diam >= dmin_o
    prof = {}
    for lab, ccn in (("reference", cr), ("other", co)):
        c = ccn[sel][:, keepD]
        prof[lab] = profile_ci(shared[sel].values, c, R["nd"][ir][sel], diam[keepD], a.n_boot)
        tab, dd, ci, dci = prof[lab]
        i100 = int(np.argmin(np.abs(diam[keepD] - 100)))
        print(f"  {lab:9s}: S(100) {tab.S[i100]:.2f} [{ci[i100, 0]:.2f}, {ci[i100, 1]:.2f}]  "
              f"S over 60-250 nm {np.nanmin(tab.S[(diam[keepD] <= 250)]):.2f}-{np.nanmax(tab.S[(diam[keepD] <= 250)]):.2f}  "
              f"D_Delta {dd:.0f} [{dci[0]:.0f}, {dci[1]:.0f}] nm")

    # 3. NDROP per year, each record
    i100f = int(np.argmin(np.abs(diam - 100)))
    yr_rows = []
    for lab, X in (("reference", R), ("other", O)):
        m = X["ok"]
        df = pd.DataFrame({"year": X["t"][m].year, "Nd": X["nd"][m], "N100": X["ccn"][m, i100f],
                           "LWP": X["lwp"][m] if X["lwp"] is not None else np.nan})
        for y, g in df.groupby("year"):
            yr_rows.append(dict(record=lab, year=y, hours=len(g), Nd_med=g.Nd.median(), N100_med=g.N100.median(),
                                Nd_over_N100=np.nanmedian(g.Nd / g.N100), LWP_med=g.LWP.median()))
    yt = pd.DataFrame(yr_rows)
    print("\n3. NDROP per year (screened hours)")
    with pd.option_context("display.float_format", "{:.2f}".format):
        print(yt.to_string(index=False))
    if a.ndrop_dir:
        print("\n   NDROP input attributes per year (first file of each year):")
        files = sorted(glob.glob(os.path.join(a.ndrop_dir, "**", "*.nc"), recursive=True) +
                       glob.glob(os.path.join(a.ndrop_dir, "**", "*.cdf"), recursive=True))
        seen = set()
        for f in files:
            y = next((p[:4] for p in os.path.basename(f).split(".") if p[:2] in ("19", "20") and p[:8].isdigit()), None)
            if y is None or y in seen:
                continue
            seen.add(y)
            with xr.open_dataset(f, decode_times=False) as d:
                att = {k: str(v)[:160] for k, v in d.attrs.items()
                       if any(s in k.lower() for s in ("input", "source", "version", "process", "doi"))}
            print(f"   {y}: {os.path.basename(f)}")
            for k, v in att.items():
                print(f"        {k}: {v}")

    rt.to_csv(f"{out_dir}/{a.name}_aerosol_overlap.csv", index=False, float_format="%.4g")
    plot(rt, prof, diam[keepD], yt, shared, rat, diam, f"{out_dir}/{a.name}_aerosol_overlap.png", a)

    if a.write_stitched:
        write_stitched(R, O, rt, diam, dmin_o, a, f"{out_dir}/{a.name}_stitched.nc")


def plot(rt, prof, dk, yt, shared, rat, diam, out, a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, NullFormatter, ScalarFormatter
    plt.rcParams.update({"font.size": 8, "legend.fontsize": 7, "legend.frameon": False,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axs = plt.subplots(2, 3, figsize=(12, 7), layout="constrained")
    ax = axs[0, 0]
    ax.fill_between(rt.D_nm, rt.ratio_q25, rt.ratio_q75, color="0.85", lw=0, label="IQR")
    ax.plot(rt.D_nm, rt.ratio_median, "k-", label="median")
    for s, c in zip(("DJF", "MAM", "JJA", "SON"), ("tab:blue", "tab:green", "tab:red", "tab:orange")):
        ax.plot(rt.D_nm, rt[f"ratio_{s}"], color=c, lw=0.8, label=s)
    ax.axhline(1, color="0.5", lw=0.7)
    ax.set(ylabel="N(>D) reference / other", title="a  aerosol ratio on shared hours")
    ax.legend(ncols=3, loc="best")
    ax = axs[0, 1]
    ax.plot(rt.D_nm, rt.r_log, "k-")
    ax.set(ylabel="r of log10 N(>D)", title="b  hour-to-hour agreement", ylim=(0, 1))
    ax = axs[0, 2]
    i100 = int(np.argmin(np.abs(diam - 100)))
    x = rat[:, i100]
    s = pd.Series(x, index=shared).replace([np.inf, -np.inf], np.nan).dropna()
    m = s.resample("MS").median()
    ax.plot(m.index, m.values, "k.-")
    ax.axhline(1, color="0.5", lw=0.7)
    ax.set(ylabel="monthly median ratio at 100 nm", title="c  ratio over time")
    import matplotlib.dates as mdates
    loc = mdates.AutoDateLocator(maxticks=6)
    ax.xaxis.set_major_locator(loc)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
    for lab, c in (("reference", "k"), ("other", "tab:orange")):
        tab, dd, ci, dci = prof[lab]
        axs[1, 0].fill_between(dk, ci[:, 0], ci[:, 1], color=c, alpha=0.15, lw=0)
        axs[1, 0].plot(dk, tab.S, color=c, label=f"{lab}: {os.path.basename(a.ref if lab == 'reference' else a.other)}")
        axs[1, 1].plot(dk, tab.delta_dex, color=c)
        if np.isfinite(dd):
            axs[1, 1].axvline(dd, color=c, ls=":", lw=0.8)
    axs[1, 0].axhline(0, color="0.5", lw=0.7)
    axs[1, 0].set(ylabel="S", title="d  S(D) on the same NDROP hours")
    axs[1, 0].legend()
    axs[1, 1].axhline(0, color="0.5", lw=0.7)
    axs[1, 1].set(ylabel="delta, dex", title="e  closure offset, same hours")
    ax = axs[1, 2]
    for lab, c in (("reference", "k"), ("other", "tab:orange")):
        g = yt[yt.record == lab]
        ax.plot(g.year, g.Nd_over_N100, "o-", color=c, label=f"{lab} Nd/N100")
    ax.set(yscale="log", ylabel="median Nd / N100 (screened hours)", title="f  NDROP vs aerosol by year")
    ax.legend()
    for ax in list(axs[0, :2]) + list(axs[1, :2]):
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(FixedLocator([20, 50, 100, 200, 300]))
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("cutoff diameter, nm")
    fig.suptitle(f"{a.name.upper()}: {os.path.basename(a.ref)} vs {os.path.basename(a.other)}", x=0.02, ha="left")
    fig.savefig(out, dpi=150)
    print(f"\nSaved {out}")


def write_stitched(R, O, rt, diam, dmin_o, a, out):
    """Reference where it exists, else other x median ratio(D); cutoffs below the other's range dropped."""
    ratio = pd.Series(rt.ratio_median.to_numpy(), index=rt.D_nm.to_numpy()).reindex(diam).to_numpy()
    times = R["t"].union(O["t"])
    ir, io = R["t"].get_indexer(times), O["t"].get_indexer(times)
    has_r = ir >= 0
    nd = np.where(has_r, R["nd"][np.maximum(ir, 0)], O["nd"][np.maximum(io, 0)])
    ccn = np.where(has_r[:, None], R["ccn"][np.maximum(ir, 0)], O["ccn"][np.maximum(io, 0)] * ratio[None, :])
    ccn[:, diam < dmin_o] = np.nan
    src = np.where(has_r, 1, 2).astype("int8")
    dsR = R["ds"]
    data = {"CDNC": ("time", nd, dict(dsR["CDNC"].attrs)),
            "CCN": (("time", "radius"), ccn, {"units": "cm-3", "long_name":
                    f"N(D > 2*radius): {os.path.basename(a.ref)} where available, else "
                    f"{os.path.basename(a.other)} x median overlap ratio(D)"}),
            "aerosol_source": ("time", src, {"long_name": "1 = reference record, 2 = other record x ratio"})}
    for v in ("cloud_frac", "drop_number_conc_toterror", "cloud_base_height", "cloud_top_height", "lwp_meas",
              "decoupling_dz", "lcl_height"):
        if v in dsR and v in O["ds"]:
            a1, a2 = dsR[v].values, O["ds"][v].values
            k1 = ~pd.DatetimeIndex(dsR.time.values).duplicated()
            k2 = ~pd.DatetimeIndex(O["ds"].time.values).duplicated()
            data[v] = ("time", np.where(has_r, a1[k1][np.maximum(ir, 0)], a2[k2][np.maximum(io, 0)]), dict(dsR[v].attrs))
    ds = xr.Dataset(data, coords={"time": times.values, "radius": dsR["radius"].values,
                                  "diameter": ("radius", diam, dict(dsR["diameter"].attrs))},
                    attrs={**{k: v for k, v in dsR.attrs.items() if k in ("site", "nd_source")},
                           "site": f"{str(dsR.attrs.get('site', a.name)).split(' (')[0]} (stitched SMPS + UHSAS)",
                           "stitched_from": f"{a.ref} + {a.other}",
                           "stitch_ratio_100nm": float(np.interp(100, rt.D_nm, rt.ratio_median)),
                           "created": datetime.now(timezone.utc).isoformat(timespec="seconds")})
    ds.to_netcdf(out, encoding={v: {"zlib": True} for v in ds.data_vars})
    print(f"Wrote {out}: {len(times)} h ({int(has_r.sum())} reference, {int((~has_r).sum())} from the other record); "
          f"cutoffs from {dmin_o:.0f} nm. Next: python arm_ena_nd_pnsd.py quicklook {out} --min-cloud-frac 0.5 "
          f"--max-rel-err 0.5 --max-cloud-base 2000 --max-cloud-top 3000")


if __name__ == "__main__":
    main()
