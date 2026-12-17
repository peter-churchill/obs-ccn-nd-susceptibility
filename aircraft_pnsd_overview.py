#!/usr/bin/env python
"""Overview of the below-cloud aerosol size distribution of every aircraft campaign: one panel per campaign, every
aerosol sizer of that campaign on the same panel, the same x and y axes on every panel.

    python aircraft_pnsd_overview.py              # figures/aircraft/aircraft_pnsd_overview.png + results/aircraft/aircraft_pnsd_overview.csv
    python aircraft_pnsd_overview.py --list       # only the table: which build file stands for which campaign x instrument

Each build in results/aircraft/*.nc with a dNdlogDp variable is one (campaign, instrument) candidate.
  campaign    first word of the file name (cirpas_<campaign>_* -> <campaign>), named and given a regime by the SOURCES
              entry with the same first word in plot_s_at_ddelta.py; campaigns not in SOURCES are drawn last
  instrument  from the file name (uhsas, pcasp, fims, dma, smps, mergedaerosolsd), else the build settings
              (--ncar-aerosol-probe / --ncar-aerosol-var, --cirpas-aerosol, --racoro-aerosol), else the aerosol folder
              name, else the reader's fixed choice (ACTIVATE / NAAMES / CAMP2Ex SMPS+LAS, ORACLES LDMA+UHSAS,
              ATom AMP merged, TCAP UHSAS); CIRPAS 'auto' builds are SMPS when they reach below 60 nm, else PCASP
  one build per instrument: CVI pairings, aerosol-median, co-located, --min-aer / --min-cloud-temp tests and
              seasonal subsets are left out; among the rest the build with the most passes (SOURCES-listed first on ties)
Line: median over passes of the pass-mean dN/dlogDp; shading: 25-75 % of passes. Only diameters where >= 50 % of
passes have a value are drawn. Each instrument keeps one colour in every panel.
"""
import argparse
import glob
import os
import re
import sys

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_s_at_ddelta import SOURCES  # noqa: E402

XLIM = (10, 3000)          # nm, every panel
YLIM = (0.1, 3e4)          # cm-3, every panel
MIN_PASSES = 5
LEAVE_OUT = re.compile(r"_vs_|_quicklook|_test|_median|aermedian|coloc|_cvi|cvi_|_min\d+|_tmin|_wet$|_dry$|_winter$|"
                       r"_summer$|_lwpqc|_relerr|_sza\d|_near|_far|_orig")
DROP = {"acapex_aircraft"}  # pre-filter ACAPEX build (reads ~1.5x low per flight, see SOURCES note)
FORMAT_DEFAULT = {"activate": "SMPS+LAS", "naames": "SMPS+LAS", "camp2ex": "SMPS+LAS", "oracles": "LDMA+UHSAS",
                  "atom": "AMP merged", "tcap": "UHSAS"}
NAME_TOKEN = [("mergedaerosolsd", "ARM merged SD"), ("uhsas", "UHSAS"), ("pcasp", "PCASP"), ("fims", "FIMS"),
              ("dma", "DMA"), ("smps", "SMPS")]
COLOR = {"UHSAS": "#1f77b4", "PCASP": "#ff7f0e", "SMPS": "#2ca02c", "DMA": "#2ca02c", "FIMS": "#8c564b",
         "SMPS+LAS": "#9467bd", "LDMA+UHSAS": "#9467bd", "AMP merged": "#9467bd", "ARM merged SD": "#e377c2",
         "LAS": "#d62728"}
CIRPAS_NAME = {"mase1": "MASE I", "mase2": "MASE II", "e-peace": "E-PEACE", "boas": "BOAS", "nice": "NiCE",
               "fase": "FASE", "macaws": "MACAWS", "monarc": "MONARC", "csm": "CSM"}
REGIME_ORDER = ["Marine", "Marine CAO", "Arctic", "Continental", "not in synthesis"]


def settings(attrs):
    return dict(re.findall(r"(\w+)=(\S+)", str(attrs.get("settings", ""))))


def instrument(stem, attrs, dmin):
    low = stem.lower()
    for tok, lab in NAME_TOKEN:
        if tok in low:
            return lab, "file name"
    s = settings(attrs)
    fmt = s.get("format", "arm")
    if fmt == "ncar":
        var = s.get("ncar_aerosol_var", "None")
        if var != "None":
            return ("UHSAS" if "UHSAS" in var.upper() else "PCASP" if "S200" in var.upper() else var), "settings"
        return s.get("ncar_aerosol_probe", "uhsas").upper(), "settings"
    if fmt == "cirpas":
        w = s.get("cirpas_aerosol", "auto")
        if w != "auto":
            return w.upper(), "settings"
        return ("SMPS" if dmin < 60 else "PCASP"), "auto (diameter range)"
    if fmt == "racoro":
        return s.get("racoro_aerosol", "pcasp").upper(), "settings"
    folder = os.path.basename(str(attrs.get("aerosol_dir", "")).rstrip("/\\")).lower()
    for tok, lab in NAME_TOKEN:
        if tok in folder:
            return lab, "aerosol folder"
    if fmt in FORMAT_DEFAULT:
        return FORMAT_DEFAULT[fmt], "reader default"
    return "unknown", f"format={fmt} folder={folder or '-'}"


def _token(stem):
    toks = stem.lower().split("_")
    return toks[1] if toks[0] == "cirpas" and len(toks) > 1 else toks[0]


def source_names():
    """token -> (campaign, regime, quality) for every aircraft source in SOURCES (activate_winter -> ACTIVATE)."""
    names = {}
    for pat, label, regime, method, quality in SOURCES:
        if method != "Aircraft":
            continue
        stem = re.sub(r"_quicklook.*$", "", pat.lstrip("/").replace("\\", ""))
        tok = _token(stem)
        name = CIRPAS_NAME.get(tok, label.split(" (")[0].split()[0]) if stem.startswith("cirpas_") else label.split(" (")[0].split()[0]
        names.setdefault(tok, (name, regime, quality))
    return names


def campaign(stem, names):
    path = f"results/aircraft/{stem}_quicklook.csv"
    listed = any(s[3] == "Aircraft" and re.search(s[0], path) for s in SOURCES)
    tok = _token(stem)
    name, regime, quality = names.get(tok, (CIRPAS_NAME.get(tok, tok.upper()), "not in synthesis", ""))
    return name, regime, quality, listed


def collect():
    rows, specs, names = [], {}, source_names()
    for f in sorted(glob.glob("results/aircraft/*.nc")):
        stem = os.path.basename(f)[:-3]
        if LEAVE_OUT.search(stem) or stem in DROP:
            continue
        try:
            ds = xr.open_dataset(f)
        except Exception as e:  # noqa: BLE001
            print(f"  skip {stem}: {e}")
            continue
        with ds:
            if "dNdlogDp" not in ds or "aerosol_diameter" not in ds.dims:
                continue
            if settings(ds.attrs).get("aerosol_pairing", "below") == "cvi":
                continue
            d = ds["aerosol_diameter"].values.astype(float)
            x = ds["dNdlogDp"].values.astype(float)
            n100 = np.nan
            if "CCN" in ds and "diameter" in ds:
                i = int(np.argmin(np.abs(ds["diameter"].values - 100)))
                c100 = ds["CCN"].values[:, i]
                n100 = float(np.nanmedian(c100)) if np.isfinite(c100).any() else np.nan
            attrs = dict(ds.attrs)
        x = np.where(x > 0, x, np.nan)
        ok = np.isfinite(x).mean(axis=0) >= 0.5
        if x.shape[0] < MIN_PASSES or not ok.any():
            continue
        inst, how = instrument(stem, attrs, d[ok].min())
        name, regime, quality, listed = campaign(stem, names)
        with np.errstate(all="ignore"):
            q = np.nanpercentile(x[:, ok], [25, 50, 75], axis=0)
        specs[stem] = (d[ok], q)
        rows.append(dict(campaign=name, regime=regime, quality=quality, listed=listed, instrument=inst, how=how, build=stem,
                         passes=x.shape[0], D_min=d[ok].min(), D_max=d[ok].max(), N100_median=n100))
    t = pd.DataFrame(rows)
    # one build per (campaign, instrument): most passes; on ties SOURCES-listed, then instrument named in the file name
    t["named"] = t.how == "file name"
    t = (t.sort_values(["campaign", "instrument", "passes", "listed", "named"], ascending=[True, True, False, False, False])
          .drop_duplicates(["campaign", "instrument"]))
    t["r_order"] = t.regime.map(lambda g: REGIME_ORDER.index(g) if g in REGIME_ORDER else len(REGIME_ORDER))
    t = t.sort_values(["r_order", "campaign", "instrument"]).drop(columns=["r_order", "named"]).reset_index(drop=True)
    return t, specs


def plot(t, specs, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False})
    camps = list(dict.fromkeys(t.campaign))
    nc = 5
    nr = int(np.ceil(len(camps) / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(2.6 * nc, 2.1 * nr), sharex=True, sharey=True, squeeze=False)
    spare = iter(["#7f7f7f", "#bcbd22", "#17becf", "#000000"])
    for ax, c in zip(axs.flat, camps):
        g = t[t.campaign == c]
        for _, r in g.iterrows():
            d, (lo, med, hi) = specs[r.build]
            col = COLOR.get(r.instrument) or next(spare)
            ax.fill_between(d, lo, hi, color=col, alpha=0.18, lw=0)
            ax.plot(d, med, color=col, lw=1.4, label=f"{r.instrument} ({r.passes})")
        ax.set(xscale="log", yscale="log", xlim=XLIM, ylim=YLIM)
        q = g.quality.iloc[0]
        ax.set_title(f"{c}  ·  {g.regime.iloc[0]}" + (f" ({q})" if q in ("parked", "low", "slope only") else ""), loc="left")
        ax.legend(loc="lower left", handlelength=1.2, borderaxespad=0.2)
        ax.grid(alpha=0.25, which="major", lw=0.4)
    for ax in list(axs.flat)[len(camps):]:
        ax.set_visible(False)
    for ax in axs[:, 0]:
        ax.set_ylabel("dN/dlogD$_p$ (cm$^{-3}$)")
    for j, ax in enumerate(axs[-1]):
        ax.set_xlabel("D (nm)")
    for j in range(nc):                                    # x labels on the lowest visible panel of each column
        col_axes = [axs[i, j] for i in range(nr) if axs[i, j].get_visible()]
        if col_axes:
            col_axes[-1].xaxis.set_tick_params(labelbottom=True)
            col_axes[-1].set_xlabel("D (nm)")
    fig.suptitle("Below-cloud aerosol by aircraft campaign and sizer: median of pass-mean spectra, 25-75 % of passes "
                 "shaded (passes in brackets)", x=0.01, ha="left", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true", help="table only, no figure")
    ap.add_argument("--out", default="figures/aircraft/aircraft_pnsd_overview.png")
    a = ap.parse_args()
    t, specs = collect()
    os.makedirs("results/aircraft", exist_ok=True)
    t.to_csv("results/aircraft/aircraft_pnsd_overview.csv", index=False, float_format="%.4g")
    with pd.option_context("display.width", 220, "display.max_rows", 200):
        print(t.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    unk = t[t.instrument == "unknown"]
    if len(unk):
        print(f"\n{len(unk)} build(s) with unknown instrument (see 'how'): name them in NAME_TOKEN or FORMAT_DEFAULT")
    if not a.list:
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        plot(t, specs, a.out)
        print(f"\n{t.campaign.nunique()} campaigns, {len(t)} campaign x instrument spectra -> {a.out}")


if __name__ == "__main__":
    main()
