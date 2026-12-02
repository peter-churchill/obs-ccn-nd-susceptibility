#!/usr/bin/env python
"""Is surface aerosol a good stand-in for the aerosol below cloud? Aircraft vs ground N(>D) on the same cloud passes.

    python aircraft_vs_ground_aerosol.py --aircraft results/aircraft/ace-ena_aircraft.nc \
        --ground results/pnsd_cache/ena_uhsas_pnsd_hourly.nc --site 39.0916 -28.0257 --name "ACE-ENA vs ENA UHSAS"

Inputs
  --aircraft  a built aircraft file (aircraft_build.py): one row per near-base cloud pass with Nd (CDNC), the median
              below-cloud aerosol N(>D) (CCN) and position;
  --ground    an hourly PNSD file covering all hours (the site_timeseries_pnsd caches in results/pnsd_cache/,
              dNdlogDp on a 10-1000 nm grid).
For every pass within --max-km of the site, the ground PNSD is averaged over +/- --max-dt-h hours around the pass and
integrated to N(>D) on the same cutoffs. Then, on the same passes and the same Nd:
  1. ground / aircraft N(>D) at each cutoff (median, IQR, correlation of the logs);
  2. S(D) and D_Delta with aircraft N(>D) and with ground N(>D) (the usual binned recipe, flight-day bootstrap);
  3. the ratio against the height of the below-cloud aerosol sample and against the pass-site distance.
A ratio near 1 with a high correlation and similar S means the surface record represents the cloud-base aerosol;
a different S means the ground sites' S carries an extra error from the surface-to-cloud mismatch.
Writes <out>.csv (per cutoff), <out>_passes.csv and <out>.png.
"""
import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import arm_ena_nd_pnsd as ae  # noqa: E402

warnings.filterwarnings("ignore", message="Mean of empty slice")


def km(lat1, lon1, lat2, lon2):
    p = np.pi / 180
    h = np.sin((lat2 - lat1) * p / 2) ** 2 + np.cos(lat1 * p) * np.cos(lat2 * p) * np.sin((lon2 - lon1) * p / 2) ** 2
    return 2 * 6371 * np.arcsin(np.sqrt(h))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--aircraft", required=True)
    ap.add_argument("--ground", required=True)
    ap.add_argument("--site", type=float, nargs=2, required=True, metavar=("LAT", "LON"))
    ap.add_argument("--name", default="aircraft vs ground")
    ap.add_argument("--max-km", type=float, default=100.0, help="pass to site distance")
    ap.add_argument("--max-dt-h", type=float, default=1.0, help="ground hours averaged around the pass (+/-)")
    ap.add_argument("--min-ground-frac", type=float, default=0.5, help="ground cutoff needs data in this share of passes")
    ap.add_argument("--n-boot", type=int, default=300)
    ap.add_argument("--out", default=None, help="output prefix (default: next to the aircraft file)")
    a = ap.parse_args()
    out = a.out or os.path.splitext(a.aircraft)[0] + "_vs_ground"

    ac = xr.open_dataset(a.aircraft)
    t = pd.DatetimeIndex(ac["time"].values)
    diam = ac["diameter"].values
    dist = km(a.site[0], a.site[1], ac["lat"].values, ac["lon"].values)
    near = dist <= a.max_km
    print(f"{a.name}: {len(t)} passes, {near.sum()} within {a.max_km:g} km of the site")

    g = xr.open_dataset(a.ground)
    gt = pd.DatetimeIndex(g["time"].values)
    gd = g["diameter"].values
    gp = g["dNdlogDp"].values
    rows, gccn = [], []
    for i in np.where(near)[0]:
        w = (gt >= t[i] - pd.Timedelta(hours=a.max_dt_h)) & (gt <= t[i] + pd.Timedelta(hours=a.max_dt_h))
        if not w.any():
            continue
        with np.errstate(all="ignore"):
            spec = np.nanmean(gp[w], axis=0)
        if not np.isfinite(spec).any():
            continue
        ok = np.isfinite(spec)
        lo, hi = np.argmax(ok), len(ok) - np.argmax(ok[::-1])          # contiguous measured range
        n = np.full(len(diam), np.nan)
        cut = (diam >= gd[lo]) & (diam <= gd[hi - 1])
        if cut.any():
            n[cut] = ae.cumulative_above(spec[lo:hi][None, :], gd[lo:hi], diam[cut])[0]
        rows.append(i)
        gccn.append(n)
    if len(rows) < 10:
        sys.exit(f"Only {len(rows)} passes have ground PNSD within +/- {a.max_dt_h:g} h; check the overlap in time.")
    idx = np.array(rows)
    G = np.array(gccn)
    A = ac["CCN"].values[idx]
    y = ac["CDNC"].values[idx]
    tt = t[idx]
    usable = (np.isfinite(G) & (G > 0)).mean(axis=0) >= a.min_ground_frac
    G[:, ~usable] = np.nan
    print(f"Matched passes: {len(idx)} on {tt.normalize().nunique()} flight days; ground cutoffs "
          f"{diam[usable].min():.0f}-{diam[usable].max():.0f} nm; median pass-site distance {np.median(dist[idx]):.0f} km")

    # 1. ratio and correlation per cutoff
    with np.errstate(all="ignore"):
        lr = np.log10(G / A)
        stats = []
        for j, d in enumerate(diam):
            ok = np.isfinite(lr[:, j])
            if ok.sum() < 10:
                stats.append((d, np.nan, np.nan, np.nan, np.nan, int(ok.sum())))
                continue
            q = np.nanpercentile(10 ** lr[ok, j], [25, 50, 75])
            r = np.corrcoef(np.log10(G[ok, j]), np.log10(A[ok, j]))[0, 1]
            stats.append((d, q[1], q[0], q[2], r, int(ok.sum())))
    st = pd.DataFrame(stats, columns=["D_nm", "ratio_ground_air", "ratio_q25", "ratio_q75", "r_log", "n"])

    # 2. S(D) and D_Delta with each aerosol record, same passes, same Nd (common mask: both records valid)
    both = np.isfinite(A) & np.isfinite(G)
    Am, Gm = np.where(both, A, np.nan), np.where(both, G, np.nan)
    res = {}
    for lab, X in (("aircraft", Am), ("ground", Gm)):
        cols = np.isfinite(X).mean(axis=0) >= 0.5
        tab, dd = ae.susceptibility_table(X[:, cols], y, diam[cols])
        sb, db = ae.bootstrap_by_day(tt.values, X[:, cols], y, diam[cols], a.n_boot)
        lo, hi = np.nanpercentile(sb, [2.5, 97.5], axis=0)
        S = np.full(len(diam), np.nan); Slo = S.copy(); Shi = S.copy()
        S[cols], Slo[cols], Shi[cols] = tab.S.to_numpy(), lo, hi
        dlo, dhi = np.nanpercentile(db, [2.5, 97.5]) if np.isfinite(db).sum() > 20 else (np.nan, np.nan)
        res[lab] = dict(S=S, lo=Slo, hi=Shi, dd=dd, dlo=dlo, dhi=dhi)
        st[f"S_{lab}"], st[f"S_{lab}_lo"], st[f"S_{lab}_hi"] = S, Slo, Shi
    i100 = int(np.argmin(np.abs(diam - 100)))
    for lab in ("aircraft", "ground"):
        r_ = res[lab]
        print(f"  S(100 nm) with {lab:8s} aerosol: {r_['S'][i100]:.2f} [{r_['lo'][i100]:.2f}, {r_['hi'][i100]:.2f}];  "
              f"D_Delta {r_['dd']:.0f} [{r_['dlo']:.0f}, {r_['dhi']:.0f}] nm")
    print(f"  ground / aircraft N(>100 nm): median {st.ratio_ground_air[i100]:.2f} "
          f"[IQR {st.ratio_q25[i100]:.2f}-{st.ratio_q75[i100]:.2f}], r(log) {st.r_log[i100]:.2f}")
    st.to_csv(out + ".csv", index=False, float_format="%.4f")
    pas = pd.DataFrame({"time": tt, "Nd": y, "dist_km": dist[idx], "aer_alt": ac["aer_alt"].values[idx],
                        "cloud_base": ac["cloud_base"].values[idx], "N100_air": A[:, i100], "N100_ground": G[:, i100]})
    pas.to_csv(out + "_passes.csv", index=False, float_format="%.3f")

    # 3. figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 4, figsize=(19, 4.3))
    ax[0].fill_between(diam, st.ratio_q25, st.ratio_q75, color="0.8")
    ax[0].plot(diam, st.ratio_ground_air, "k-", lw=1.8)
    ax[0].axhline(1, color="0.4", ls=":")
    ax[0].set(xscale="log", yscale="log", xlabel="cutoff D (nm)", ylabel="ground / aircraft N(>D)", title="(a) ratio, median and IQR")
    a2 = ax[0].twinx(); a2.plot(diam, st.r_log, color="#D9822B", lw=1.2); a2.set_ylabel("r of log N(>D)", color="#D9822B"); a2.set_ylim(0, 1)
    for lab, c in (("aircraft", "#1f77b4"), ("ground", "#d62728")):
        r_ = res[lab]
        ax[1].fill_between(diam, r_["lo"], r_["hi"], color=c, alpha=0.15, lw=0)
        ax[1].plot(diam, r_["S"], color=c, lw=1.8, label=f"{lab} aerosol (D$_\\Delta$ {r_['dd']:.0f} nm)")
        if np.isfinite(r_["dd"]):
            ax[1].axvline(r_["dd"], color=c, ls="--", lw=0.8)
    ax[1].axhline(0, color="0.5", lw=0.8)
    ax[1].set(xscale="log", xlabel="cutoff D (nm)", ylabel="S(D)", title="(b) S with each aerosol record, same passes")
    ax[1].legend(fontsize=8)
    ax[2].loglog(pas.N100_air, pas.N100_ground, "o", ms=4, alpha=0.6)
    lim = np.nanpercentile(np.r_[pas.N100_air, pas.N100_ground], [1, 99]); lim = [lim[0] / 1.5, lim[1] * 1.5]
    ax[2].plot(lim, lim, "k--", lw=0.8); ax[2].set(xlim=lim, ylim=lim, xlabel="aircraft below-cloud N(>100 nm), cm$^{-3}$",
                                                   ylabel="ground N(>100 nm), cm$^{-3}$", title="(c) per pass")
    ax[3].plot(pas.aer_alt, pas.N100_ground / pas.N100_air, "o", ms=4, alpha=0.6)
    ax[3].axhline(1, color="0.4", ls=":")
    ax[3].set(yscale="log", xlabel="altitude of the aircraft aerosol sample (m)", ylabel="ground / aircraft N(>100 nm)",
              title="(d) against sampling height")
    fig.suptitle(f"{a.name}: {len(idx)} passes on {tt.normalize().nunique()} flight days, within {a.max_km:g} km, "
                 f"ground +/- {a.max_dt_h:g} h", fontsize=11)
    fig.tight_layout()
    fig.savefig(out + ".png", dpi=150, bbox_inches="tight")
    print(f"Wrote {out}.png, {out}.csv, {out}_passes.csv")


if __name__ == "__main__":
    main()
