#!/usr/bin/env python
"""Map of every source in the S(100 nm) / D_Delta synthesis: ground sites, ships and aircraft campaigns.

    python plot_s_at_ddelta.py            # first, so results/s_at_ddelta.csv is current
    python station_map.py                 # figures/synthesis/station_map.png
    python station_map.py --color-by S100 # colour by S(100 nm) instead of regime (also: D_Delta)
    python station_map.py --no-labels

Which sources: the rows of results/s_at_ddelta.csv (the synthesis table written by plot_s_at_ddelta.py).
Where:
  * Aircraft: every near-base cloud pass from the built file (lat/lon of each pass), when the file is here;
    otherwise the campaign's approximate centre (AIRCRAFT_FALLBACK).
  * Ground sites and ships: SITE_COORDS (degrees N, E; approximate, a few km). A row whose label is not there is
    listed on screen and skipped; add it to SITE_COORDS.
  * Cloudnet sites paired with a distant aerosol station: a thin line to the aerosol station (AEROSOL_SITE).
Symbols: marker = method (as in plot_s_at_ddelta.MK), colour = regime (plot_s_at_ddelta.REG_COL) or a sequential
colour scale for --color-by; hollow = quality "low", "slope only" or "parked".
Panels: (a) the world, (b) North America, (c) Europe; sources inside a zoom panel are labelled there.
Needs cartopy (conda install -c conda-forge cartopy); the first run downloads Natural Earth coastlines.
"""
import argparse
import os
import re
import sys

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_s_at_ddelta import MK, REG_COL  # noqa: E402

# label prefix (before " (") -> (lat, lon)
SITE_COORDS = {
    "SGP": (36.607, -97.488), "ENA": (39.091, -28.026), "LASIC": (-7.967, -14.350),
    "EPCAPE pier": (32.867, -117.257), "EPCAPE Mt Soledad": (32.840, -117.250),
    "Puijo": (62.909, 27.655), "Pallas": (67.973, 24.116), "Zeppelin": (78.908, 11.881),
    "Ny-Alesund": (78.923, 11.922), "Hyytiala": (61.845, 24.288), "Norunda": (60.086, 17.479),
    "Kenttarova": (67.988, 24.243), "Mace Head": (53.326, -9.904), "Leipzig": (51.333, 12.389),
    "Melpitz": (51.526, 12.928), "Cabauw": (51.968, 4.927), "Granada": (37.164, -3.605),
    "Bucharest": (44.348, 26.029), "Palaiseau": (48.713, 2.208), "Schneefernerhaus": (47.417, 10.980),
    "Maido": (-21.079, 55.383), "Bankhead": (34.342, -87.338), "Andoya": (69.278, 16.009),
    "Oliktok": (70.495, -149.886), "Chilbolton": (51.144, -1.437), "Lindenberg": (52.208, 14.118),
    "Juelich": (50.908, 6.413), "Munich": (48.148, 11.573), "Sodankyla": (67.367, 26.629),
    "MOSAiC": (85.5, 90.0),       # drifting ice camp, Oct 2019 - Sep 2020: drawn near the middle of the drift
    "AO2018": (89.0, 30.0),       # icebreaker Oden near the pole, Aug-Sep 2018
}
# Cloudnet site -> aerosol station used for it, when it is not on site (lat, lon, name)
AEROSOL_SITE = {
    "Chilbolton": (51.571, -1.325, "Harwell"), "Lindenberg": (51.526, 12.928, "Melpitz"),
    "Juelich": (50.305, 6.001, "Vielsalm"), "Munich": (47.801, 11.010, "Hohenpeissenberg"),
}
# campaign -> approximate centre of the cloud sampling, when the built file is not available
AIRCRAFT_FALLBACK = {
    "ACTIVATE": (37.0, -72.0), "ACE-ENA": (39.1, -28.0), "NAAMES": (45.0, -40.0), "CAMP2Ex": (14.0, 121.0),
    "ORACLES": (-12.0, 5.0), "SOCRATES": (-55.0, 145.0), "CSET": (32.0, -140.0), "VOCALS-REx": (-20.0, -75.0),
    "ACAPEX": (38.0, -125.0), "ACME-V": (70.5, -150.0), "HI-SCALE": (36.6, -97.5), "CACTI": (-32.1, -64.7),
    "GoAmazon": (-3.2, -60.6), "RACORO": (36.6, -97.5),
}
HOLLOW = ("low", "slope only", "parked")
# where a cluster's label goes (key: any name in the cluster); default right. Tweak here if labels collide.
LABEL_POS = {"ENA": "below", "LASIC": "left", "Cabauw": "above", "Chilbolton": "left", "Juelich": "below",
             "EPCAPE pier": "left", "CSET": "left", "SGP": "below", "NAAMES": "above", "ACTIVATE": "right",
             "AO2018 fog": "left"}
# zoom panels: title, (lon0, lon1, lat0, lat1), projection centre (lon, lat); sources inside are labelled there,
# not on the world map
REGIONS = [("North America", (-156, -62, 18, 74), (-110, 45)), ("Europe", (-14, 36, 35, 81), (11, 55))]


def base_name(label):
    return label.split(" (")[0].strip()


def site_coords(label):
    """SITE_COORDS entry whose key the label starts with (longest key wins: 'EPCAPE Mt Soledad' before 'EPCAPE')."""
    keys = sorted((k for k in SITE_COORDS if label.startswith(k)), key=len, reverse=True)
    return SITE_COORDS[keys[0]] if keys else None


def built_nc(quicklook_csv):
    stem = quicklook_csv[: -len("_quicklook.csv")]
    for c in (stem, re.sub(r"_(relerr|sza\d+)$", "", stem), re.sub(r"_relerr(_sza\d+)?$", "", stem)):
        if os.path.exists(c + ".nc"):
            return c + ".nc"
    return None


def aircraft_positions(row):
    nc = built_nc(str(row.file))
    if nc:
        with xr.open_dataset(nc) as ds:
            la = next((v for v in ("lat", "latitude") if v in ds), None)
            lo = next((v for v in ("lon", "longitude") if v in ds), None)
            if la and lo:
                lat, lon = ds[la].values.astype(float), ds[lo].values.astype(float)
                ok = np.isfinite(lat) & np.isfinite(lon)
                if ok.any():
                    return lat[ok], lon[ok], "passes"
    key = next((k for k in AIRCRAFT_FALLBACK if base_name(row.label).startswith(k)), None)
    if key:
        la, lo = AIRCRAFT_FALLBACK[key]
        return np.array([la]), np.array([lo]), "centre"
    return None, None, None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", default="results/s_at_ddelta.csv")
    ap.add_argument("--color-by", choices=["regime", "S100", "D_Delta"], default="regime")
    ap.add_argument("--no-labels", action="store_true")
    ap.add_argument("--out", default="figures/synthesis/station_map.png")
    a = ap.parse_args()
    t = pd.read_csv(a.table)
    rows, missing, camp = [], [], {}
    for r in t.itertuples():
        if r.method == "Aircraft":
            lat, lon, how = aircraft_positions(r)
            key = base_name(r.label).split()[0]                          # one marker per campaign (ACTIVATE winter + summer)
            if lat is not None and key in camp:
                i = camp[key]
                r0, la0, lo0, h0 = rows[i]
                rows[i] = (r0._replace(label=key), np.concatenate([la0, lat]), np.concatenate([lo0, lon]), h0)
                print(f"{r.label:28s} merged into {key}")
                continue
            if lat is not None:
                camp[key] = len(rows)
                r = r._replace(label=key) if key != base_name(r.label) else r
        else:
            c = site_coords(r.label)
            lat, lon, how = (np.array([c[0]]), np.array([c[1]]), "site") if c else (None, None, None)
        if lat is None:
            missing.append(r.label)
            continue
        rows.append((r, lat, lon, how))
        print(f"{r.label:28s} {r.method:15s} {how:7s} {len(lat):5d} point(s)  "
              f"lat {np.median(lat):6.1f}  lon {np.median(lon):7.1f}")
    if missing:
        print("\nNo coordinates (add to SITE_COORDS or AIRCRAFT_FALLBACK): " + ", ".join(missing))
    plot(rows, a)


def plot(rows, a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.transforms as mtransforms
    from matplotlib.lines import Line2D
    try:
        import cartopy.crs as ccrs
        import cartopy.feature as cfeature
    except ImportError:
        sys.exit("cartopy is needed: conda install -c conda-forge cartopy")
    plt.rcParams.update({"font.size": 8, "legend.fontsize": 7, "legend.frameon": False, "savefig.dpi": 300})
    pc = ccrs.PlateCarree()
    fig = plt.figure(figsize=(7.2, 7.4), layout="constrained")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.05])
    axw = fig.add_subplot(gs[0, :], projection=ccrs.Robinson(central_longitude=0))
    axw.set_global()
    zooms = []
    for k, (title, ext, (clon, clat)) in enumerate(REGIONS):
        ax = fig.add_subplot(gs[1, k], projection=ccrs.LambertConformal(central_longitude=clon, central_latitude=clat,
                                                                        standard_parallels=(clat - 10, clat + 10)))
        ax.set_extent(ext, crs=pc)
        zooms.append((ax, ext))
        lon0, lon1, lat0, lat1 = ext
        xs, ys = np.r_[np.linspace(lon0, lon1, 30), [lon1] * 30, np.linspace(lon1, lon0, 30), [lon0] * 30], \
            np.r_[[lat0] * 30, np.linspace(lat0, lat1, 30), [lat1] * 30, np.linspace(lat1, lat0, 30)]
        axw.plot(xs, ys, transform=pc, color="0.3", lw=0.6, ls="--")
    for ax in [axw] + [z[0] for z in zooms]:
        sc = "110m" if ax is axw else "50m"
        ax.add_feature(cfeature.LAND.with_scale(sc), facecolor="0.92", edgecolor="none")
        ax.add_feature(cfeature.COASTLINE.with_scale(sc), lw=0.4, edgecolor="0.5", facecolor="none")
        if ax is not axw:
            ax.add_feature(cfeature.BORDERS.with_scale(sc), lw=0.25, edgecolor="0.7", facecolor="none")

    if a.color_by == "regime":
        color = lambda r: REG_COL.get(r.regime, "0.4")                    # noqa: E731
        norm = cmap = None
    else:
        vals = np.array([getattr(r, a.color_by) for r, *_ in rows], float)
        cmap = plt.get_cmap("viridis")                                    # sequential
        norm = matplotlib.colors.Normalize(np.nanpercentile(vals, 2), np.nanpercentile(vals, 98))
        color = lambda r: cmap(norm(getattr(r, a.color_by))) if np.isfinite(getattr(r, a.color_by)) else "0.6"  # noqa: E731

    inside = lambda ext, la, lo: ext[2] <= la <= ext[3] and ext[0] <= lo <= ext[1]   # noqa: E731
    in_any = lambda la, lo: any(inside(e, la, lo) for _, e in zooms)                 # noqa: E731
    # one marker per source; sources at (nearly) the same place share a cluster: markers side by side, one label
    pts = {ax: [] for ax in [axw] + [z[0] for z in zooms]}
    for r, lat, lon, how in rows:
        c = color(r)
        hollow = str(r.quality) in HOLLOW
        name = base_name(r.label)
        for ax, ext in [(axw, None)] + zooms:
            if ext is not None and not any(inside(ext, la, lo) for la, lo in zip(lat, lon)):
                continue
            if how == "passes":                                           # aircraft: every cloud pass, small
                ax.scatter(lon, lat, s=3, marker=".", color=c, alpha=0.5, lw=0, transform=pc, zorder=3)
                la, lo = float(np.median(lat)), float(np.median(lon))
            else:
                la, lo = float(lat[0]), float(lon[0])
            pts[ax].append(dict(name=name, la=la, lo=lo, c=c, hollow=hollow, mk=MK.get(r.method, "o")))
            if ext is not None and name in AEROSOL_SITE:
                bl, bo, bn = AEROSOL_SITE[name]
                ax.plot([lo, bo], [la, bl], transform=pc, color=c, lw=0.6, zorder=4)
                ax.scatter([bo], [bl], s=8, marker="x", color="0.2", lw=0.6, transform=pc, zorder=4)
    for ax, pl in pts.items():
        thr = 2.5 if ax is axw else 0.6                                   # cluster radius, degrees latitude
        clusters = []
        for p in pl:
            cl = next((k for k in clusters if abs(k[0]["la"] - p["la"]) < thr
                       and abs(k[0]["lo"] - p["lo"]) < thr / max(np.cos(np.radians(p["la"])), 0.2)), None)
            (cl.append(p) if cl is not None else clusters.append([p]))
        for cl in clusters:
            n, step = len(cl), 7.0
            for i, p in enumerate(cl):
                tr = mtransforms.offset_copy(pc._as_mpl_transform(ax), fig=fig, x=(i - (n - 1) / 2) * step,
                                             y=0, units="points")
                ax.scatter([p["lo"]], [p["la"]], s=30 if ax is not axw else 22, marker=p["mk"], transform=tr,
                           zorder=5, facecolor="white" if p["hollow"] else p["c"],
                           edgecolor=p["c"] if p["hollow"] else "k", lw=1.0 if p["hollow"] else 0.4)
            if a.no_labels or (ax is axw and in_any(cl[0]["la"], cl[0]["lo"])):
                continue
            names = list(dict.fromkeys(p["name"] for p in cl))
            for pre in ("ACTIVATE", "EPCAPE"):                            # "ACTIVATE winter, summer"
                same = [x for x in names if x.startswith(pre + " ")]
                if len(same) > 1:
                    names = [pre + " " + ", ".join(x[len(pre) + 1:] for x in same)] + [x for x in names if x not in same]
            pos = next((LABEL_POS[p["name"]] for p in cl if p["name"] in LABEL_POS), "right")
            half = (n - 1) / 2 * step
            xy, ha, va = {"right": ((half + 5, 0), "left", "center"), "left": ((-half - 5, 0), "right", "center"),
                          "above": ((0, 5), "center", "bottom"), "below": ((0, -5), "center", "top")}[pos]
            ax.annotate("\n".join(names), (cl[0]["lo"], cl[0]["la"]), xycoords=pc._as_mpl_transform(ax),
                        xytext=xy, textcoords="offset points", ha=ha, va=va, fontsize=6.5, zorder=6, linespacing=1.0)
    axw.set_title("a", loc="left", fontweight="bold", fontsize=9)
    for (ax, _), (title, *_), l in zip(zooms, REGIONS, "bcd"):
        ax.set_title(l, loc="left", fontweight="bold", fontsize=9)
        ax.set_title(title, loc="center", fontsize=8)

    meth = sorted({r.method for r, *_ in rows})
    h1 = [Line2D([], [], ls="", marker=MK.get(m, "o"), mfc="0.6", mec="k", mew=0.4, ms=6, label=m) for m in meth]
    h1 += [Line2D([], [], ls="", marker="o", mfc="white", mec="0.4", ms=6, label="hollow: low quality / slope only"),
           Line2D([], [], ls="", marker=".", color="0.4", ms=5, label="aircraft: one dot per cloud pass"),
           Line2D([], [], color="0.4", lw=0.6, marker="x", ms=4, label="line to the aerosol station")]
    if a.color_by == "regime":
        regs = [g for g in REG_COL if any(r.regime == g for r, *_ in rows)]
        h2 = [Line2D([], [], ls="", marker="o", mfc=REG_COL[g], mec="k", mew=0.4, ms=6, label=g) for g in regs]
        fig.legend(handles=h1 + h2, loc="outside lower center", ncols=4)
    else:
        fig.legend(handles=h1, loc="outside lower center", ncols=3)
        fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), ax=[axw] + [z[0] for z in zooms], shrink=0.5,
                     label="S(100 nm)" if a.color_by == "S100" else "D$_Δ$, nm")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    fig.savefig(a.out, bbox_inches="tight")
    print(f"\nSaved {a.out}")


if __name__ == "__main__":
    main()
