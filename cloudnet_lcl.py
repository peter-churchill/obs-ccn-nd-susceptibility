#!/usr/bin/env python
"""Cloud base minus surface LCL (boundary-layer coupling) at every ground site: NDROP and Cloudnet.

    python cloudnet_lcl.py --stage list                  # sites, LCL source, how many model files are local
    python cloudnet_lcl.py --stage download              # login node: Cloudnet model files for the built days
    python cloudnet_lcl.py --stage plot                  # LCL per hour, figure and table (quick; login node is fine)
    python cloudnet_lcl.py --stage plot --extra results/lindenberg/lindenberg_cloudnet.nc results/munich/munich_cloudnet.nc

Surface LCL from the Lawrence (2005) approximation, 125 m per K of dew-point depression (Magnus dew point), as in
arm_ena_nd_pnsd.read_met_lcl. dz = cloud base - LCL; dz <= 150 m counts as coupled, as in site_cloud_heights.ipynb.
  * NDROP builds: decoupling_dz already in the file (ARM surface met, built with --met-dir).
  * Cloudnet builds: LCL from the Cloudnet model file of each day (ECMWF where available; the portal serves the best
    model for each day), from its 2-m temperature and humidity if present, else its lowest model level.
    Cloudnet cloud base is the lowest reliable liquid pixel above the radar.
Hours: cloud_frac >= --min-cf (0.5), as in the cloud-height notebook. Mountain sites (Maido, Schneefernerhaus) are
drawn but the LCL there is of the air at the station, so "coupled" means something different.
Writes results/<site>/<build>_lcl.csv (hourly LCL and dz for Cloudnet builds), results/cloud_heights/decoupling_all_sites.csv
and figures/cloud_heights/decoupling_all_sites.png (one panel per regime, step histograms as for the ARM sites).
"""
import argparse
import glob
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_s_at_ddelta import SOURCES, SKIP  # noqa: E402

API = "https://cloudnet.fmi.fi/api"
COUPLED_DZ = 150.0
EXTRA_REGIME = {"lindenberg": "Continental", "munich": "Continental", "juelich": "Continental",
                "chilbolton": "Continental", "cabauw": "Continental", "sodankyla": "Boreal"}
REG_ORDER = ["Marine", "Boreal", "Continental", "Arctic"]


# ------------------------------------------------------------------ sources
def built_file(csv):
    stem = csv[: -len("_quicklook.csv")]
    for c in (stem, re.sub(r"_(relerr|sza\d+)$", "", stem), re.sub(r"_relerr(_sza\d+)?$", "", stem)):
        if os.path.exists(c + ".nc"):
            return c + ".nc"
    return None


def site_id(nc):
    with xr.open_dataset(nc) as ds:
        d = str(ds.attrs.get("der_dir", "")).replace("\\", "/")
        parent = ds.attrs.get("derived_from")
    if not d and parent and os.path.exists(parent):
        return site_id(parent)
    m = re.search(r"cloudnet/([^/]+)/", d + "/")
    return m.group(1) if m else None


def sources(extra):
    out, seen = [], set()
    for csv in sorted(glob.glob("results/**/*_quicklook.csv", recursive=True)):
        p = csv.replace("\\", "/")
        if any(re.search(s, p) for s in SKIP) or "_lwpqc" in p:
            continue
        src = next((s for s in SOURCES if re.search(s[0], p)), None)
        if src is None or src[3] not in ("Cloudnet", "Ground NDROP") or src[1] in seen:
            continue
        nc = built_file(p)
        if nc is None:
            continue
        seen.add(src[1])
        out.append(dict(label=src[1], regime=src[2], method=src[3], quality=src[4], nc=nc,
                        site=site_id(nc) if src[3] == "Cloudnet" else None))
    for nc in extra:
        s = site_id(nc)
        with xr.open_dataset(nc) as ds:
            lab = str(ds.attrs.get("site", s)).split(" (")[0]
        out.append(dict(label=lab, regime=EXTRA_REGIME.get(s, "Other"), method="Cloudnet", quality="new", nc=nc, site=s))
    return out


def build_days(nc):
    with xr.open_dataset(nc) as ds:
        return sorted(set(pd.DatetimeIndex(ds.time.values).normalize()))


# ------------------------------------------------------------------ model files
def api(path, **params):
    for attempt in range(4):
        try:
            with urllib.request.urlopen(f"{API}/{path}?{urllib.parse.urlencode(params, doseq=True)}", timeout=300) as r:
                return json.load(r)
        except OSError as e:
            if attempt == 3:
                raise
            print(f"   retry: {e}")
            time.sleep(5 * (attempt + 1))


def download_model(site, days):
    out = os.path.join("data", "cloudnet", site, "model")
    os.makedirs(out, exist_ok=True)
    want = {f"{d:%Y-%m-%d}" for d in days}
    files = []
    for y in sorted({d.year for d in days}):
        files += [f for f in api("model-files", site=site, dateFrom=f"{y}-01-01", dateTo=f"{y}-12-31")
                  if f["measurementDate"] in want]
    gb = sum(int(f.get("size") or 0) for f in files) / 1e9
    n = dict(have=0, got=0, failed=0)
    print(f"{site} model: {len(files)} of {len(want)} days ({gb:.2f} GB) -> {out}", flush=True)
    for f in files:
        dest = os.path.join(out, f["filename"])
        if os.path.exists(dest) and os.path.getsize(dest) == int(f.get("size") or -1):
            n["have"] += 1
            continue
        for attempt in range(3):
            try:
                with urllib.request.urlopen(f["downloadUrl"], timeout=300) as r, open(dest + ".part", "wb") as fh:
                    while chunk := r.read(1 << 20):
                        fh.write(chunk)
                os.replace(dest + ".part", dest)
                n["got"] += 1
                break
            except Exception as e:                     # network hiccup: retry, then report
                if attempt == 2:
                    print(f"  failed {f['filename']}: {e}")
                    n["failed"] += 1
                time.sleep(5)
    print(f"  {n}", flush=True)


def _first(ds, names):
    return next((n for n in names if n in ds), None)


def model_lcl(f):
    """Hourly surface LCL (m) from one Cloudnet model file; None if the file lacks temperature or humidity."""
    with xr.open_dataset(f) as ds:
        t = pd.DatetimeIndex(ds["time"].values)
        tn = _first(ds, ["sfc_temp_2m", "temperature_2m", "t2m"])
        if tn is not None:
            T = ds[tn].values.astype(float)
            rn, qn, pn = _first(ds, ["sfc_rh_2m", "rh_2m"]), _first(ds, ["sfc_q_2m", "q_2m"]), _first(ds, ["sfc_pressure"])
            rh = ds[rn].values.astype(float) if rn else None
            q = ds[qn].values.astype(float) if qn else None
            p = ds[pn].values.astype(float) if pn else None
        else:
            if "temperature" not in ds:
                return None
            h = ds["height"].values.astype(float) if "height" in ds else None
            if h is None:
                k = int(np.nanargmax(np.nanmean(ds["pressure"].values, axis=0))) if "pressure" in ds else 0
            else:                                              # lowest level, whatever the level order
                k = int(np.nanargmin(np.nanmean(h, axis=0) if h.ndim == 2 else h))
            T = ds["temperature"].values[:, k].astype(float)
            rh = ds["rh"].values[:, k].astype(float) if "rh" in ds else None
            q = ds["q"].values[:, k].astype(float) if "q" in ds else None
            p = ds["pressure"].values[:, k].astype(float) if "pressure" in ds else None
    Tc = T - 273.15 if np.nanmedian(T) > 150 else T
    if rh is not None:
        rh = rh * 100.0 if np.nanmax(rh) <= 1.5 else rh
    elif q is not None and p is not None:
        e = q * p / (0.622 + 0.378 * q)                          # Pa
        es = 611.2 * np.exp(17.625 * Tc / (243.04 + Tc))
        rh = 100.0 * e / es
    else:
        return None
    rh = np.clip(rh, 1, 100)
    a, b = 17.625, 243.04
    g = np.log(rh / 100.0) + a * Tc / (b + Tc)
    td = b * g / (a - g)
    s = pd.Series(125.0 * (Tc - td), index=t)
    return s.groupby(s.index.floor("h")).mean()


def lcl_for_build(src):
    """Hourly LCL and dz for a Cloudnet build; cached in results/<site>/<build>_lcl.csv."""
    cache = src["nc"][:-3] + "_lcl.csv"
    with xr.open_dataset(src["nc"]) as ds:
        t = pd.DatetimeIndex(ds.time.values).floor("h")
        base = ds["cloud_base_height"].values.astype(float) if "cloud_base_height" in ds else np.full(len(t), np.nan)
    if os.path.exists(cache):
        c = pd.read_csv(cache, index_col=0, parse_dates=True)
        if len(c) == len(t):
            return c
    files = {(re.findall(r"(\d{8})", os.path.basename(f)) or [None])[0]: f
             for f in glob.glob(os.path.join("data", "cloudnet", src["site"], "model", "*.nc"))}
    parts = []
    for d in sorted({f"{x:%Y%m%d}" for x in t.normalize()}):
        if d in files:
            try:
                s = model_lcl(files[d])
            except (OSError, ValueError, KeyError):
                s = None
            if s is not None:
                parts.append(s)
    lcl = pd.concat(parts) if parts else pd.Series(dtype=float)
    lcl = lcl[~lcl.index.duplicated()].reindex(t)
    c = pd.DataFrame({"lcl_height": lcl.to_numpy(), "cloud_base_height": base,
                      "decoupling_dz": base - lcl.to_numpy()}, index=t)
    c.to_csv(cache, float_format="%.1f")
    return c


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["list", "download", "plot"], default="list")
    ap.add_argument("--extra", nargs="*", default=[], help="further Cloudnet builds not yet in plot_s_at_ddelta.SOURCES")
    ap.add_argument("--min-cf", type=float, default=0.5)
    ap.add_argument("--out", default="figures/cloud_heights/decoupling_all_sites.png")
    a = ap.parse_args()
    srcs = sources([x for x in a.extra if os.path.exists(x)])

    if a.stage == "list":
        for s in srcs:
            n = len(glob.glob(f"data/cloudnet/{s['site']}/model/*.nc")) if s["site"] else 0
            how = "ARM met (in file)" if s["method"] == "Ground NDROP" else f"model files {n} / {len(build_days(s['nc']))} days"
            print(f"{s['label']:26s} {s['method']:12s} {s['regime']:11s} {s['quality']:9s} site={s['site']}  {how}")
        return
    if a.stage == "download":
        for s in srcs:
            if s["method"] == "Cloudnet" and s["site"]:
                download_model(s["site"], build_days(s["nc"]))
        return

    rows, data = [], []
    for s in srcs:
        with xr.open_dataset(s["nc"]) as ds:
            cf = ds["cloud_frac"].values
            if s["method"] == "Ground NDROP":
                dz = ds["decoupling_dz"].values if "decoupling_dz" in ds else np.full(len(cf), np.nan)
                lcl_src = "ARM surface met"
            else:
                dz = None
        if dz is None:
            if not s["site"]:
                print(f"{s['label']}: no Cloudnet site id; skipped")
                continue
            c = lcl_for_build(s)
            dz = c["decoupling_dz"].to_numpy()
            lcl_src = "Cloudnet model"
        dz = dz[(cf >= a.min_cf) & np.isfinite(dz)]
        if len(dz) < 20:
            print(f"{s['label']:26s} {len(dz)} h with dz; skipped")
            continue
        r = dict(site=s["label"], regime=s["regime"], method=s["method"], quality=s["quality"], lcl_from=lcl_src,
                 hours=len(dz), dz_median=float(np.median(dz)), dz_q25=float(np.percentile(dz, 25)),
                 dz_q75=float(np.percentile(dz, 75)), pct_coupled=float(100 * np.mean(dz <= COUPLED_DZ)))
        rows.append(r)
        data.append((r, dz))
        print(f"{s['label']:26s} {lcl_src:15s} {len(dz):5d} h  dz median {r['dz_median']:6.0f} m "
              f"[{r['dz_q25']:.0f}, {r['dz_q75']:.0f}]  {r['pct_coupled']:4.0f}% coupled", flush=True)
    if not rows:
        sys.exit("no site with cloud base and LCL")
    os.makedirs("results/cloud_heights", exist_ok=True)
    pd.DataFrame(rows).sort_values(["regime", "pct_coupled"]).to_csv(
        "results/cloud_heights/decoupling_all_sites.csv", index=False, float_format="%.1f")
    plot(data, a.out)
    print(f"\nSaved results/cloud_heights/decoupling_all_sites.csv and {a.out}")


def plot(data, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "legend.fontsize": 6.5, "legend.frameon": False, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.dpi": 300})
    regs = [r for r in REG_ORDER + ["Other"] if any(d[0]["regime"] == r for d in data)]
    fig, axs = plt.subplots(len(regs), 1, figsize=(7.2, 2.3 * len(regs)), sharex=True, layout="constrained",
                            squeeze=False)
    bins = np.arange(-1000, 3050, 50)
    for ax, reg in zip(axs[:, 0], regs):
        dd = sorted([d for d in data if d[0]["regime"] == reg], key=lambda d: -d[0]["pct_coupled"])
        cols = plt.cm.tab10.colors if len(dd) <= 10 else plt.cm.tab20.colors
        for (r, dz), col in zip(dd, cols):
            ls = "-" if r["method"] == "Ground NDROP" else "--"
            ax.hist(np.clip(dz, -1000, 3000), bins=bins, histtype="step", lw=1.4, ls=ls, color=col, density=True,
                    label=f"{r['site']} ({'NDROP' if r['method'] == 'Ground NDROP' else 'Cloudnet'}): "
                          f"{r['pct_coupled']:.0f}% coupled, {r['hours']} h")
        ax.axvline(COUPLED_DZ, color="k", ls=":", lw=1)
        ax.set_ylabel("density")
        ax.set_title(reg, loc="left", fontsize=9)
        ax.legend(loc="upper right", ncols=1 if len(dd) <= 6 else 2)
    axs[-1, 0].set_xlabel("cloud base − surface LCL, m   (solid: NDROP with ARM met; dashed: Cloudnet with model LCL)")
    axs[-1, 0].set_xlim(-1000, 3000)
    for k, ax in enumerate(axs[:, 0]):
        ax.text(-0.01, 1.02, "abcde"[k], transform=ax.transAxes, fontweight="bold", fontsize=10, ha="right", va="bottom")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, bbox_inches="tight")


if __name__ == "__main__":
    main()
