#!/usr/bin/env python
"""Cloudnet Nd at Kenttarova against in-situ Nd at Pallas (Sammaltunturi, 565 m asl, 5.5 km away, ~220 m higher).

    python kenttarova_insitu_check.py --cloudnet results/kenttarova/kenttarova_cloudnet_gen.nc \
        --der-dir data/cloudnet/kenttarova/der_all
    python kenttarova_insitu_check.py ... --cut-um 2 --min-cf 0.3

References (hourly)
  twin   twin-inlet Nd, Virtanen et al. 2025 (data/virtanen/Pallas_Nd_CCN.csv; to Dec 2015)
  FSSP   PaCE FSSP-100 (Doulgeris et al. 2022), Nd above --cut-um, hours with probe cloud_frac >= 0.5
  CAS    PaCE CAS, same (2012-2019)
Cloudnet: the hourly build (CDNC, cloud_frac, cloud base/top, lwp_meas), hours with cloud_frac >= --min-cf.
Probe Nd from pallas_pace_build.read_probe (all probe hours, not only those with a Virtanen PNSD).

The station samples a cloud only when the cloud covers the fell, so the comparison is split by the Kenttarova cloud
base: base <= --station-agl + 200 m (cloud at or just above station level) and higher. For each day the LWP source
is read from the der file's "source" attribute: a microwave radiometer (HATPRO etc.) or the RPG radar's passive channel.

Writes results/kenttarova_insitu/: hourly.csv (all matched hours), summary.csv, kenttarova_vs_insitu.png.
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pallas_pace_build import read_probe  # noqa: E402

MWR_NAMES = ("HATPRO", "Radiometrics", "MP-3000", "MWR", "HUMPRO", "Microwave radiometer")


def lwp_source(der_dir, days):
    """'radiometer' / 'radar' / 'unknown' per day, from the der (or categorize) file's source attribute."""
    out = {}
    if not der_dir:
        return out
    for d in days:
        f = sorted(glob.glob(os.path.join(der_dir, f"{d:%Y%m%d}_*.nc")))
        if not f:
            continue
        try:
            with xr.open_dataset(f[0]) as ds:
                s = str(ds.attrs.get("source", ""))
        except OSError:
            continue
        out[d] = "radiometer" if any(m.lower() in s.lower() for m in MWR_NAMES) else ("radar" if s else "unknown")
    return out


def stats(x, y):
    k = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
    if k.sum() < 3:
        return dict(n=int(k.sum()), ratio=np.nan, r=np.nan, ratio_iqr=np.nan)
    q = x[k] / y[k]
    return dict(n=int(k.sum()), ratio=float(np.median(q)), r=float(np.corrcoef(np.log10(x[k]), np.log10(y[k]))[0, 1]),
                ratio_iqr=float(np.quantile(q, 0.75) / np.quantile(q, 0.25)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cloudnet", default="results/kenttarova/kenttarova_cloudnet_gen.nc")
    ap.add_argument("--der-dir", default="data/cloudnet/kenttarova/der_all", help="for the LWP source per day")
    ap.add_argument("--twin", default="data/virtanen/Pallas_Nd_CCN.csv")
    ap.add_argument("--pace-dir", default="data/pallas_pace")
    ap.add_argument("--cut-um", type=float, default=3.0)
    ap.add_argument("--min-cf", type=float, default=0.5)
    ap.add_argument("--station-agl", type=float, default=220.0, help="Pallas station height above Kenttarova, m")
    ap.add_argument("--out-dir", default="results/kenttarova_insitu")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    with xr.open_dataset(a.cloudnet) as ds:
        cn = pd.DataFrame({"Nd_cloudnet": ds["CDNC"].values, "cf": ds["cloud_frac"].values,
                           "base": ds["cloud_base_height"].values, "top": ds["cloud_top_height"].values,
                           "lwp": ds["lwp_meas"].values if "lwp_meas" in ds else np.nan},
                          index=pd.DatetimeIndex(ds.time.values))
    cn = cn[(cn.cf >= a.min_cf) & np.isfinite(cn.Nd_cloudnet)]
    print(f"Cloudnet: {len(cn)} h with cloud_frac >= {a.min_cf} ({cn.index.min():%Y-%m} to {cn.index.max():%Y-%m}); "
          f"by year {cn.index.year.value_counts().sort_index().to_dict()}")

    refs = {}
    tw = pd.read_csv(a.twin, parse_dates=["Time"], index_col="Time").sort_index()
    refs["twin"] = tw[~tw.index.duplicated()]["Nd"]
    for probe in ("FSSP", "CAS"):
        h = read_probe(a.pace_dir, probe, a.cut_um)
        if h is not None:
            refs[probe] = h.loc[h.cloud_frac >= 0.5, "Nd"]

    j = cn.copy()
    for k, s in refs.items():
        j[f"Nd_{k}"] = s.reindex(j.index).to_numpy()
    j = j[j[[f"Nd_{k}" for k in refs]].notna().any(axis=1)]
    src = lwp_source(a.der_dir, sorted(set(j.index.normalize())))
    j["lwp_source"] = [src.get(t.normalize(), "unknown") for t in j.index]
    j["low_cloud"] = j.base <= a.station_agl + 200
    j.index.name = "time"
    j.to_csv(f"{a.out_dir}/hourly.csv", float_format="%.4g")
    print(f"Matched hours with any in-situ Nd: {len(j)}; LWP source {j.lwp_source.value_counts().to_dict()}")
    if j.empty:
        sys.exit("No Cloudnet hour overlaps an in-situ hour: use the build with generated der (2015/2017/2019).")

    rows = []
    for k in refs:
        y = f"Nd_{k}"
        groups = [("all", j), *[(f"year {yr}", g) for yr, g in j.groupby(j.index.year)],
                  *[(f"LWP {s}", g) for s, g in j.groupby("lwp_source")],
                  (f"base <= {a.station_agl + 200:.0f} m", j[j.low_cloud]), (f"base > {a.station_agl + 200:.0f} m", j[~j.low_cloud])]
        for lab, g in groups:
            s = stats(g.Nd_cloudnet.to_numpy(float), g[y].to_numpy(float))
            if s["n"]:
                rows.append(dict(reference=k, group=lab, **s))
    summ = pd.DataFrame(rows)
    summ.to_csv(f"{a.out_dir}/summary.csv", index=False, float_format="%.3g")
    pd.set_option("display.width", 140)
    print(f"\nCloudnet / in-situ Nd (median ratio, r of log10 Nd, IQR of the ratio as a factor); probe Nd above {a.cut_um:g} um")
    print(summ.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    plot(j, list(refs), a)


def plot(j, refs, a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, len(refs) + 1, figsize=(4 * (len(refs) + 1), 3.8), constrained_layout=True)
    years = sorted(set(j.index.year))
    col = dict(zip(years, plt.cm.viridis(np.linspace(0, 0.9, max(len(years), 1)))))
    for i, k in enumerate(refs):
        g = j[j[f"Nd_{k}"].notna()]
        for yr, gy in g.groupby(g.index.year):
            for low, mk in ((True, "o"), (False, "^")):
                gg = gy[gy.low_cloud == low]
                ax[i].scatter(gg[f"Nd_{k}"], gg.Nd_cloudnet, s=10, marker=mk, color=col[yr], alpha=0.7,
                              label=f"{yr}, {'low' if low else 'high'} base ({len(gg)})" if len(gg) else None)
        lim = [5, 3000]
        ax[i].plot(lim, lim, color="0.5", lw=0.8, ls="--")
        ax[i].set(xscale="log", yscale="log", xlim=lim, ylim=lim, xlabel=f"{k} Nd at Pallas, cm⁻³",
                  ylabel="Cloudnet Nd at Kenttärova, cm⁻³")
        ax[i].set_title(f"{chr(97 + i)}  vs {k} ({len(g)} h)", loc="left", fontsize=9)
        ax[i].legend(fontsize=6, frameon=False)
    k = ax[-1]
    for ref in refs:
        g = j[j[f"Nd_{ref}"].notna() & (j.lwp > 0)]
        k.scatter(g.lwp * (1e3 if g.lwp.median() < 5 else 1), g.Nd_cloudnet / g[f"Nd_{ref}"], s=8, alpha=0.6, label=ref)
    k.axhline(1, color="0.5", lw=0.8)
    k.set(xscale="log" if (j.lwp > 0).any() else "linear", yscale="log", xlabel="Cloudnet LWP, g m⁻²", ylabel="Cloudnet / in-situ Nd")
    k.set_title(f"{chr(97 + len(refs))}  ratio vs LWP", loc="left", fontsize=9)
    k.legend(fontsize=7, frameon=False)
    fn = f"{a.out_dir}/kenttarova_vs_insitu.png"
    fig.savefig(fn, dpi=150)
    print("wrote", fn)


if __name__ == "__main__":
    main()
