#!/usr/bin/env python
"""PaCE 2022 (Pallas, 19-26 Sep 2022): kite-borne FCDP droplet number in cloud vs the Pallas DMPS (EBAS FI0096G).

    python pace_build.py
    python pace_build.py --dmps data/ebas/kenttarova/FI0096G.2012*.lev2.nc --min-nd 10 --min-lwc 0.01

Per flight (files MPDS.MPCKplus.b1.*.nc with a Level1/fcdp group; take-off and landing times read from the matching
importDataFromFlight*.py), following the authors' import scripts (Bagheri et al., Zenodo doi:10.5281/zenodo.14938135):
  swept volume = TAS * 3.25e-7 m2, TAS = pss8 instrument_calibrated_speed_wrt_air / 0.647 * 1.09 (FCDP sample volume),
  per-second median TAS, TAS > 100 m/s rejected; Nd = FCDP counts in bins >= --min-diam um / swept volume;
  LWC from the bin mid-diameters.
In cloud: Nd >= --min-nd and LWC >= --min-lwc. In-cloud seconds are averaged to 1-minute means (>= 30 s in cloud).
Each minute is paired with the hourly Pallas DMPS (whole air at Sammaltunturi, 565 m) of that hour:
  N(>100 nm), N_total, Nd / N(>100), and the effective activation diameter D_act where N(>D_act) = Nd.
D_act is the per-flight analogue of D_Delta: if the surface DMPS represents the cloud's aerosol, D_act should fall near
the Pallas D_Delta of the synthesis and stay steady with height in the cloud.
Writes results/pace/pace_minutes.csv, pace_flights.csv and pace_overview.png.
"""
import argparse
import glob
import os
import re
import sys

import netCDF4
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cloudnet_build import read_ebas_psd  # noqa: E402

EDGES_UM = np.array([1.0, 1.5, 3.0, 4.5, 6.0, 8.0, 10, 12, 14, 16, 18, 21, 24, 27, 30, 33, 36, 39, 42, 46, 50])
CROSS = 3.25e-07          # m2, FCDP sample area (authors' import scripts)
CUT = np.geomspace(10, 500, 80)


def per_second(t, v):
    s = pd.Series(np.asarray(v, float), index=np.floor(np.asarray(t, float)).astype(np.int64))
    return s.groupby(level=0).median()


def flight_window(nc_path):
    stamp = re.search(r"(\d{8})\.(\d{4})\.nc$", nc_path).groups()
    scr = os.path.join(os.path.dirname(nc_path), f"importDataFromFlight{stamp[0]}_{stamp[1]}.py")
    txt = open(scr).read()
    t0 = float(re.search(r"timeTakeoff\s*=\s*([\d.]+)", txt).group(1))
    t1 = float(re.search(r"timeLanding\s*=\s*([\d.]+)", txt).group(1))
    return t0, t1


def read_flight(path, a):
    t0, t1 = flight_window(path)
    with netCDF4.Dataset(path) as f:
        f.set_auto_mask(False)
        if "fcdp" not in f["Level1"].groups:
            return None
        h = f["Level1"]["fcdp"]["better_histograms"]
        tp = np.asarray(h["time"][:], float)
        counts = np.asarray(h["particle_bin_counts_2darray"][:], float)
        p = f["Level1"]["pss8"]
        tt = np.asarray(p["time"][:], float)
        tas = np.asarray(p["instrument_calibrated_speed_wrt_air"][:], float)
        ok = (np.asarray(p["validity_instrument_calibrated_speed_wrt_air"][:]) == 0) & (tt >= t0) & (tt <= t1)
        nav = f["Level1"]["sbg"]["filtered_nav"]
        tn = np.asarray(nav["time"][:], float)
        alt = np.asarray(nav["alt"][:], float)
        okn = (alt < 2e3) & (tn >= t0) & (tn <= t1)
    tas_s = per_second(tt[ok], tas[ok] / 0.647 * 1.09)
    tas_s[tas_s > 100] = np.nan
    alt_s = per_second(tn[okn], alt[okn])
    sec = np.floor(tp).astype(np.int64)
    inflight = (tp >= t0) & (tp <= t1)
    vol = 1e6 * tas_s.reindex(sec).to_numpy() * CROSS            # cm3 per second
    mid = np.sqrt(EDGES_UM[1:] * EDGES_UM[:-1])
    nb = min(counts.shape[1], len(mid))
    n_bin = counts[:, :nb] / vol[:, None]                         # cm-3 per bin
    use = EDGES_UM[:nb] >= a.min_diam
    nd = np.nansum(n_bin[:, use], axis=1)
    lwc = np.nansum(n_bin * (np.pi / 6) * mid[:nb] ** 3, axis=1) * 1e-6   # g m-3
    df = pd.DataFrame({"Nd": nd, "LWC": lwc, "alt": alt_s.reindex(sec).to_numpy()},
                      index=pd.to_datetime(sec, unit="s"))
    df = df[inflight & np.isfinite(vol)]
    ground = np.nanpercentile(alt_s.to_numpy(), 2) if len(alt_s) else np.nan
    df["alt_agl"] = df.alt - ground
    cloud = (df.Nd >= a.min_nd) & (df.LWC >= a.min_lwc)
    g = df[cloud].groupby(df[cloud].index.floor("min"))
    m = g.mean()
    m["n_s"] = g.size()
    return m[m.n_s >= 30], len(df), int(cloud.sum()), ground


def d_act(ccn_row, nd):
    ok = np.isfinite(ccn_row) & (ccn_row > 0)
    if ok.sum() < 3 or not np.isfinite(nd) or nd <= 0:
        return np.nan
    c, d = ccn_row[ok], CUT[ok]                                   # N(>D) decreases with D
    if nd > c[0] or nd < c[-1]:
        return np.nan
    return float(np.exp(np.interp(np.log(nd), np.log(c[::-1]), np.log(d[::-1]))))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default="data/insitu/pallas_pace2022")
    ap.add_argument("--dmps", nargs="+", default=None, help="EBAS Pallas DMPS file(s) (default: data/ebas/*/FI0096G.*.lev2.nc)")
    ap.add_argument("--min-nd", type=float, default=10.0)
    ap.add_argument("--min-lwc", type=float, default=0.01)
    ap.add_argument("--min-diam", type=float, default=1.5, help="lowest FCDP bin edge counted as a droplet (um)")
    ap.add_argument("--out", default="results/pace")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dm = a.dmps or sorted(glob.glob("data/ebas/*/FI0096G.*.lev2.nc"))
    ccn, aux, dr = read_ebas_psd(dm, CUT)
    ccn.columns = range(ccn.shape[1])
    print(f"Pallas DMPS: {len(dm)} file(s), {len(ccn)} hours, {dr[0]:.0f}-{dr[1]:.0f} nm")
    i100 = int(np.argmin(np.abs(CUT - 100)))
    rows, flights = [], []
    for f in sorted(glob.glob(os.path.join(a.dir, "MPDS.MPCKplus.b1.*.nc"))):
        name = os.path.basename(f)[17:30]
        try:
            r = read_flight(f, a)
        except Exception as e:
            print(f"  {name}: !!! {type(e).__name__}: {e}")
            continue
        if r is None:
            print(f"  {name}: no FCDP")
            continue
        m, n_all, n_cloud, ground = r
        hr = m.index.floor("h")
        has = hr.isin(ccn.index)
        m["N100"] = np.where(has, ccn.reindex(hr)[i100].to_numpy(), np.nan)
        m["N_tot"] = np.where(has, aux["N_tot"].reindex(hr).to_numpy(), np.nan)
        m["D_act"] = [d_act(ccn.loc[h].to_numpy(float), nd) if ok else np.nan
                      for h, nd, ok in zip(hr, m.Nd, has)]
        m["flight"] = name
        rows.append(m)
        s = dict(flight=name, seconds=n_all, cloud_seconds=n_cloud, cloud_minutes=len(m),
                 launch_alt_m=round(ground), alt_agl_min=m.alt_agl.min(), alt_agl_max=m.alt_agl.max(),
                 Nd_median=m.Nd.median(), LWC_median=m.LWC.median(), N100_dmps=m.N100.median(),
                 Ntot_dmps=m.N_tot.median(), Nd_over_N100=(m.Nd / m.N100).median(), D_act_median=m.D_act.median(),
                 D_act_q25=m.D_act.quantile(0.25), D_act_q75=m.D_act.quantile(0.75))
        flights.append(s)
        print(f"  {name}: {n_all} s in flight, {n_cloud} s in cloud -> {len(m)} min; Nd {s['Nd_median']:.0f} cm-3, "
              f"DMPS N100 {s['N100_dmps']:.0f}, Ntot {s['Ntot_dmps']:.0f}; D_act {s['D_act_median']:.0f} nm "
              f"[{s['D_act_q25']:.0f}-{s['D_act_q75']:.0f}]; {s['alt_agl_min']:.0f}-{s['alt_agl_max']:.0f} m above launch")
    if not rows:
        sys.exit("No in-cloud FCDP minutes.")
    allm = pd.concat(rows)
    allm.to_csv(os.path.join(a.out, "pace_minutes.csv"), float_format="%.4g")
    fl = pd.DataFrame(flights)
    fl.to_csv(os.path.join(a.out, "pace_flights.csv"), index=False, float_format="%.4g")
    print(f"\nAll flights: {len(allm)} in-cloud minutes; median Nd {allm.Nd.median():.0f}, Nd/N100 {(allm.Nd / allm.N100).median():.2f}, "
          f"D_act {allm.D_act.median():.0f} nm [IQR {allm.D_act.quantile(.25):.0f}-{allm.D_act.quantile(.75):.0f}]")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
    cmap = plt.get_cmap("tab10")
    for i, (fn, g) in enumerate(allm.groupby("flight")):
        ax[0].plot(g.Nd, g.alt_agl, "o", ms=3, color=cmap(i), label=fn)
        ax[1].plot(g.N100, g.Nd, "o", ms=3, color=cmap(i))
        ax[2].plot(g.D_act, g.alt_agl, "o", ms=3, color=cmap(i))
    ax[0].set(xscale="log", xlabel="FCDP Nd (cm$^{-3}$)", ylabel="height above launch (m)", title="(a) in-cloud Nd by flight")
    ax[0].legend(fontsize=7)
    lim = [5, 2000]
    ax[1].plot(lim, lim, "k--", lw=0.8)
    ax[1].set(xscale="log", yscale="log", xlim=lim, ylim=lim, xlabel="Pallas DMPS N(>100 nm), same hour (cm$^{-3}$)",
              ylabel="FCDP Nd (cm$^{-3}$)", title="(b) Nd vs surface N(>100)")
    ax[2].set(xscale="log", xlabel="D$_{act}$: N(>D) = Nd (nm)", ylabel="height above launch (m)",
              title="(c) effective activation diameter")
    fig.suptitle("PaCE 2022 kite FCDP vs Pallas DMPS (1-min in-cloud means)")
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "pace_overview.png"), dpi=150)
    print(f"Wrote {a.out}/pace_minutes.csv, pace_flights.csv, pace_overview.png")


if __name__ == "__main__":
    main()
