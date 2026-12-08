#!/usr/bin/env python
"""Pallas: cloud-probe Nd (PaCE FSSP-100 and CAS, Doulgeris et al. 2022) against the twin-inlet Nd of Virtanen et al.

    python pallas_pace_build.py --pace-dir data/pallas_pace --nd data/virtanen/Pallas_Nd_CCN.csv \
        --pnsd data/virtanen/Pallas_PNSD.csv --out-dir results/pace_probe_check
    python pallas_pace_build.py ... --cut-um 2          # sensitivity to the lower droplet size

Input: the PaCE files from https://doi.org/10.23728/FMI-B2SHARE.988739D21B824C709084E88ED6C6D54B
(Doulgeris et al. 2022, ESSD 14, 637), PACE.<year>.<FSSP|CAS>.nc with the matching .csv. One row per in-cloud minute
(the files hold in-cloud minutes only; blocked-inlet minutes and CAS minutes not facing the wind already removed).
  * Time from the .csv (year, month, day, hour, min): the .nc time is float32 seconds, which is only good to ~1-2 min.
  * The size-distribution values have an undocumented scale (sum of value*dlog10D is ~1/60 of Nc, constant within a
    file), so Nd above the cut is Nc times the fraction of the spectrum above the cut (dlog10D-weighted, the bin holding
    the cut split in log D). Nc counts from 0.51 um (CAS) or ~1 um (FSSP since 2009); the cut makes probes and years
    comparable (2005 FSSP bins start at 1.2-3 um).
Hourly: mean over the in-cloud minutes; cloud_frac = in-cloud minutes / 60.
CCN(D) from the Virtanen Pallas total-inlet PNSD (as in virtanen_build.py), so S and D_Delta differ only in the Nd.

Writes to --out-dir (no "pallas" in the paths, so plot_s_at_ddelta.SOURCES does not pick them up as the Pallas entry):
  pace_<probe>.nc               all probe hours with a PNSD
  pace_<probe>_shared.nc        probe hours that also have a twin-inlet Nd
  pace_twin_on_<probe>.nc       the twin-inlet Nd on exactly those hours (cloud_frac from the probe)
  pace_hourly.csv               hourly probe and twin-inlet Nd side by side
  pace_vs_twin.png              FSSP vs twin, CAS vs twin, FSSP vs CAS, probe/twin ratio vs droplet size
Then: for f in results/pace_probe_check/pace_*.nc; do python arm_ena_nd_pnsd.py quicklook $f --min-cloud-frac 0.5; done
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

PROBES = ("FSSP", "CAS")


def frac_above(lo, hi, w, cut):
    """Fraction of sum(w * dlog10 D) above cut (um) per row; the bin holding the cut is split in log D."""
    dl = np.log10(hi / lo)
    part = np.clip(np.log10(hi / cut) / dl, 0, 1)            # share of each bin above the cut
    tot = (w * dl).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(tot > 0, (w * dl * part).sum(axis=1) / tot, np.nan)


def read_probe(pace_dir, probe, cut):
    rows = []
    for f in sorted(glob.glob(os.path.join(pace_dir, f"PACE.*.{probe}.nc"))):
        year = int(re.search(r"PACE\.(\d{4})\.", f).group(1))
        c = pd.read_csv(f[:-3] + ".csv", usecols=["year", "month", "day", "hour", "min"])
        with xr.open_dataset(f, decode_times=False) as d:
            if len(c) != d.sizes["time"]:
                print(f"  skip {os.path.basename(f)}: csv and nc lengths differ")
                continue
            lo = d.size_bin_lower_limit.values.astype(float)
            hi = d.size_bin_upper_limit.values.astype(float)
            w = d.number_concentration_of_cloud_droplets.values.astype(float)
            g = lambda v: d[v].values.astype(float)                                    # noqa: E731
            nc, ed, vis, temp = g("total_number_concentration"), g("effective_diameter"), g("visibility"), g("temperature")
        for x in (w, nc, ed, vis, temp):
            x[x < -9000] = np.nan
        w[w < 0] = np.nan
        t = pd.to_datetime(dict(year=c.year, month=c.month, day=c.day, hour=c.hour, minute=c["min"]))
        fr = frac_above(lo, hi, np.nan_to_num(w), cut)
        df = pd.DataFrame({"Nc_all": nc, "frac_above_cut": fr, "Nd": nc * fr, "ED": ed, "visibility": vis,
                           "T": temp, "year": year}, index=t.values)
        df = df[~df.index.duplicated()]
        print(f"  {os.path.basename(f)}: {len(df)} in-cloud minutes, bins {lo[0]:.2f}-{hi[-1]:.0f} um, "
              f"median Nc {np.nanmedian(nc):.0f}, Nd(>={cut:g} um) {np.nanmedian(df.Nd):.0f} cm-3 "
              f"(median {100 * np.nanmedian(fr):.0f}% of Nc above the cut)")
        rows.append(df)
    if not rows:
        return None
    m = pd.concat(rows).sort_index()
    m = m[m.Nd > 0]
    g = m.groupby(m.index.floor("h"))
    h = g.mean()
    h["n_minutes"] = g.size()
    h["cloud_frac"] = (h.n_minutes / 60.0).clip(upper=1.0)
    h["year"] = g["year"].first()
    return h


def read_pnsd(path):
    p = pd.read_csv(path, index_col="Time", na_values=["NA", "NaN", ""])
    p.index = pd.to_datetime(p.index, format="mixed")
    p = p[~p.index.duplicated()]
    return p, np.array([float(c.lstrip("X")) for c in p.columns])


def ccn_for(p, d, hours, min_valid):
    pm = p.reindex(hours)
    rows = pm.notna().mean(axis=1).to_numpy() >= 0.5             # hours with a PNSD at all (none before Aug 2005)
    good = pm[rows].notna().mean().to_numpy() >= min_valid if rows.any() else np.zeros(pm.shape[1], bool)
    if not good.any():
        return None, None, None
    i0, i1 = np.argmax(good), len(good) - np.argmax(good[::-1])
    arr, dd = pm.to_numpy(float)[:, i0:i1], d[i0:i1]
    arr[arr < 0] = np.nan
    ok = np.isfinite(arr).mean(axis=1) >= 0.9
    ccn = cumulative_above(arr, dd, 2.0 * RADII_NM)
    band = cumulative_above(arr, dd, np.array([dd[0], 20.0, 100.0]))
    ccn[~ok], band[~ok] = np.nan, np.nan
    return ccn, band, dd


def write(out, h, nd, ccn, band, dd, site, note, extra=None):
    ds = xr.Dataset(
        {"CDNC": ("time", nd, {"units": "cm-3", "long_name": note}),
         "CCN": (("time", "radius"), ccn, {"units": "cm-3", "long_name": "N(D > 2*radius) from the hourly total-inlet PNSD"}),
         "cloud_frac": ("time", h.cloud_frac.to_numpy(float), {"units": "1", "long_name": "in-cloud minutes / 60 (probe)"}),
         "N_tot": ("time", band[:, 0], {"units": "cm-3"}),
         "N_aitken_20_100": ("time", band[:, 1] - band[:, 2], {"units": "cm-3"}),
         **{k: ("time", v) for k, v in (extra or {}).items()}},
        coords={"time": h.index.values,
                "radius": ("radius", RADII_NM, {"units": "nm", "long_name": "cutoff radius"}),
                "diameter": ("radius", 2.0 * RADII_NM, {"units": "nm", "long_name": "cutoff diameter"})},
        attrs={"site": site, "pnsd_range_nm": f"{dd[0]:.1f}-{dd[-1]:.0f}",
               "source": "PaCE cloud probes (Doulgeris et al. 2022, ESSD 14, 637); twin-inlet Nd and PNSD from Virtanen et al. 2025",
               "created": datetime.now(timezone.utc).isoformat(timespec="seconds")})
    ds.to_netcdf(out, encoding={v: {"zlib": True} for v in ds.data_vars})
    print(f"  wrote {out}: {len(h)} h ({int((h.cloud_frac >= 0.5).sum())} with cloud_frac >= 0.5)")


def stats(x, y):
    ok = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
    if ok.sum() < 3:
        return ok.sum(), np.nan, np.nan, np.nan
    r = x[ok] / y[ok]
    return int(ok.sum()), float(np.median(r)), float(np.corrcoef(np.log10(x[ok]), np.log10(y[ok]))[0, 1]), \
        float(np.percentile(r, 75) / np.percentile(r, 25))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pace-dir", default="data/pallas_pace")
    ap.add_argument("--nd", default="data/virtanen/Pallas_Nd_CCN.csv")
    ap.add_argument("--pnsd", default="data/virtanen/Pallas_PNSD.csv")
    ap.add_argument("--out-dir", default="results/pace_probe_check")
    ap.add_argument("--cut-um", type=float, default=3.0, help="lower droplet diameter for the probe Nd (um)")
    ap.add_argument("--min-bin-valid", type=float, default=0.95)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    tag = "" if a.cut_um == 3.0 else f"_cut{a.cut_um:g}um"

    twin = pd.read_csv(a.nd, parse_dates=["Time"], index_col="Time").sort_index()
    twin = twin[~twin.index.duplicated()]["Nd"]
    p, d = read_pnsd(a.pnsd)
    print(f"Twin-inlet Nd: {len(twin)} h {twin.index.min():%Y-%m} to {twin.index.max():%Y-%m}; "
          f"PNSD {p.index.min():%Y-%m} to {p.index.max():%Y-%m}")

    hourly = {}
    for probe in PROBES:
        print(f"\n{probe} (Nd from D >= {a.cut_um:g} um):")
        h = read_probe(a.pace_dir, probe, a.cut_um)
        if h is None:
            print("  no files")
            continue
        h = h[(h.index >= p.index.min()) & (h.index <= p.index.max())]
        h["Nd_twin"] = twin.reindex(h.index).to_numpy()
        hourly[probe] = h
        ccn, band, dd = ccn_for(p, d, h.index, a.min_bin_valid)
        if ccn is None:
            print("  no PNSD for these hours")
            continue
        k = np.isfinite(ccn).any(axis=1)                           # drop probe hours without a PNSD (e.g. 2004)
        print(f"  {k.sum()} of {len(h)} probe hours have a PNSD ({dd[0]:.0f}-{dd[-1]:.0f} nm)")
        h, ccn, band = h[k], ccn[k], band[k]
        hourly[probe] = h
        low = probe.lower()
        extra = {"Nc_all": h.Nc_all.to_numpy(), "frac_above_cut": h.frac_above_cut.to_numpy(),
                 "effective_diameter": h.ED.to_numpy(), "n_minutes": h.n_minutes.to_numpy(float),
                 "Nd_twin": h.Nd_twin.to_numpy()}
        write(f"{a.out_dir}/pace_{low}{tag}.nc", h, h.Nd.to_numpy(), ccn, band, dd,
              f"Pallas PaCE {probe} (D >= {a.cut_um:g} um)", f"{probe} droplet number, D >= {a.cut_um:g} um, hourly mean", extra)
        s = h.Nd_twin.notna().to_numpy()
        if s.sum() >= 10:
            hs = h[s]
            ex = {k: v[s] for k, v in extra.items()}
            write(f"{a.out_dir}/pace_{low}{tag}_shared.nc", hs, hs.Nd.to_numpy(), ccn[s], band[s], dd,
                  f"Pallas PaCE {probe}, twin-inlet hours", f"{probe} droplet number, D >= {a.cut_um:g} um", ex)
            if not tag:
                write(f"{a.out_dir}/pace_twin_on_{low}.nc", hs, hs.Nd_twin.to_numpy(), ccn[s], band[s], dd,
                      f"Pallas twin inlet on PaCE {probe} hours", "twin-inlet Nd (Virtanen et al. 2025)", ex)

    if not hourly:
        sys.exit("No PaCE files found in " + a.pace_dir)
    # ---- side by side
    j = pd.DataFrame(index=sorted(set().union(*[h.index for h in hourly.values()])))
    j["Nd_twin"] = twin.reindex(j.index).to_numpy()
    for probe, h in hourly.items():
        for c in ("Nd", "Nc_all", "ED", "cloud_frac", "n_minutes"):
            j[f"{c}_{probe.lower()}"] = h[c].reindex(j.index).to_numpy()
    j["year"] = j.index.year
    j.index.name = "time"
    j.to_csv(f"{a.out_dir}/pace_hourly{tag}.csv", float_format="%.3g")

    print(f"\nHourly comparison (cloud_frac >= 0.5 for the probe), median ratio, r of log10 Nd, IQR ratio of the ratio:")
    pairs = [(f"Nd_{p.lower()}", "Nd_twin", f"{p}/twin") for p in hourly] + \
            ([("Nd_fssp", "Nd_cas", "FSSP/CAS")] if len(hourly) == 2 else [])
    for x, y, lab in pairs:
        cf = j[f"cloud_frac_{x.split('_')[1]}"]
        if y == "Nd_cas":
            cf = np.minimum(cf, j["cloud_frac_cas"])
        sel = j[cf >= 0.5]
        n, med, r, iqr = stats(sel[x].to_numpy(), sel[y].to_numpy())
        print(f"  {lab:10s} all: n {n:4d}  ratio {med:5.2f}  r {r:5.2f}  IQR x{iqr:.1f}")
        for yr, g in sel.groupby("year"):
            n, med, r, _ = stats(g[x].to_numpy(), g[y].to_numpy())
            if n:
                print(f"  {'':10s} {yr}: n {n:4d}  ratio {med:5.2f}  r {r:5.2f}")
    plot(j, hourly, a, f"{a.out_dir}/pace_vs_twin{tag}.png")


def plot(j, hourly, a, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "legend.fontsize": 7, "legend.frameon": False, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.dpi": 300})
    years = sorted(j.year.unique())
    col = dict(zip(years, plt.cm.viridis(np.linspace(0, 0.9, len(years)))))
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.2), layout="constrained")
    lim = (3, 1000)
    panels = [(f"Nd_{p.lower()}", "Nd_twin", f"{p} Nd (≥ {a.cut_um:g} µm), cm$^{{-3}}$", "twin-inlet Nd, cm$^{-3}$")
              for p in hourly]
    if len(hourly) == 2:
        panels.append(("Nd_fssp", "Nd_cas", "FSSP Nd, cm$^{-3}$", "CAS Nd, cm$^{-3}$"))
    for ax, (x, y, xl, yl) in zip(axs, panels):
        for yr in years:
            g = j[j.year == yr]
            ax.scatter(g[x], g[y], s=4, color=col[yr], lw=0, alpha=0.7, label=str(yr))
        ax.plot(lim, lim, "k-", lw=0.7)
        ax.set(xscale="log", yscale="log", xlim=lim, ylim=lim, xlabel=xl, ylabel=yl)
        ax.set_aspect("equal")
    ax = axs[len(panels)]
    for p in hourly:
        r = j[f"Nd_{p.lower()}"] / j.Nd_twin
        ax.scatter(j[f"ED_{p.lower()}"], r, s=4, lw=0, alpha=0.6, label=p)
    ax.axhline(1, color="k", lw=0.7)
    ax.set(yscale="log", ylim=(0.05, 20), xlabel="effective diameter, µm", ylabel="probe / twin-inlet Nd")
    ax.legend(loc="upper left", markerscale=2)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncols=len(l), markerscale=2, title="PaCE campaign")
    for ax in axs[len(panels) + 1:]:
        ax.set_visible(False)
    for ax, l in zip(axs, "abcd"):
        ax.set_title(l, loc="left", fontweight="bold", fontsize=9)
    fig.savefig(out, bbox_inches="tight")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
