#!/usr/bin/env python
"""Aircraft campaigns side by side: S(100 nm) and the closure diameter D_Delta with 95 % CIs, below-cloud
pairing (docs/observational_synthesis.csv) plus the in-cloud CVI estimates (ACE-ENA; ACTIVATE job 6454890).

    python plot_aircraft_comparison.py [--out figures/aircraft/aircraft_campaign_comparison.png]
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
p = argparse.ArgumentParser()
p.add_argument("--synthesis", default=str(HERE / "docs" / "observational_synthesis.csv"))
p.add_argument("--out", default=str(HERE / "figures" / "aircraft" / "aircraft_campaign_comparison.png"))
a_ = p.parse_args()

plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "xtick.direction": "out", "ytick.direction": "out",
                     "savefig.dpi": 400, "savefig.bbox": "tight", "legend.frameon": False})

syn = pd.read_csv(a_.synthesis)
air = syn[syn.method == "Aircraft"].copy()
air["kind"] = "below"
air["camp"] = air.source.str.split(" ").str[0]
# in-cloud CVI estimates: ACE-ENA from docs/cvi_pairing_notes.md (no CI stored); ACTIVATE from activate_cvi.sbatch
cvi = pd.DataFrame([
    dict(source="ACE-ENA, in-cloud CVI total", camp="ACE-ENA", regime="Marine", n=152, S=0.72, S_lo=np.nan, S_hi=np.nan,
         D_Delta_nm=112, D_lo=np.nan, D_hi=np.nan, kind="cvi"),
    dict(source="ACTIVATE, CVI residual only", camp="ACTIVATE", regime="Marine", n=746, S=0.184, S_lo=-0.027, S_hi=0.376,
         D_Delta_nm=128, D_lo=114, D_hi=145, kind="cvi"),
    dict(source="ACTIVATE, CVI total", camp="ACTIVATE", regime="Marine", n=22, S=0.034, S_lo=-2.748, S_hi=0.581,
         D_Delta_nm=136, D_lo=106, D_hi=246, kind="cvi"),
])
order_reg = ["Marine CAO", "Marine", "Arctic", "Continental"]
base = air.assign(reg_i=air.regime.map({r: i for i, r in enumerate(order_reg)})).sort_values(
    ["reg_i", "S"], ascending=[True, False], na_position="last")
last_of = {c: base[base.camp == c].index[-1] for c in base.camp.unique()}
rows = []
for idx, r in base.iterrows():
    rows.append(r)
    if last_of[r.camp] == idx:                       # CVI rows once, after the campaign's last below-cloud row
        rows += [c for _, c in cvi[cvi.camp == r.camp].iterrows()]
R = pd.DataFrame(rows).reset_index(drop=True)
R["y"] = np.arange(len(R))[::-1]

pal = {"Marine": "#0072B2", "Marine CAO": "#56B4E9", "Arctic": "#009E73", "Continental": "#D55E00"}
fig, (a, b) = plt.subplots(1, 2, figsize=(6.45, 4.8), sharey=True, gridspec_kw=dict(wspace=0.06))
SLO = -1.0
for _, r in R.iterrows():
    col = pal[r.regime]
    cv = r.kind == "cvi"
    mk = dict(marker="D" if cv else "o", ms=5 if cv else 5.5, mfc="white" if cv else col, mec=col, mew=1.3, ls="none", zorder=3)
    for ax, v, lo, hi in ((a, r.S, r.S_lo, r.S_hi), (b, r.D_Delta_nm, r.D_lo, r.D_hi)):
        if np.isfinite(v):
            if np.isfinite(lo):
                ax.plot([max(lo, SLO) if ax is a else lo, hi], [r.y, r.y], color=col, lw=1.4, alpha=0.6 if cv else 0.9, zorder=2)
                if ax is a and lo < SLO:
                    ax.annotate("", xy=(SLO, r.y), xytext=(SLO + 0.12, r.y), arrowprops=dict(arrowstyle="->", color=col, lw=1.2))
            ax.plot([v], [r.y], **mk)
        elif ax is a:
            ax.text(0.05, r.y, "n.d.", va="center", ha="left", fontsize=7, color="0.45")
for x in (0, 1):
    a.axvline(x, color="0.75", lw=0.8, ls=(0, (3, 3)), zorder=1)
a.set_yticks(R.y)
a.set_yticklabels([f"{s} ({int(n)})" for s, n in zip(R.source, R.n)])
for t, k in zip(a.get_yticklabels(), R.kind):
    if k == "cvi":
        t.set_color("0.35")
        t.set_style("italic")
a.set_xlim(SLO, 1.8)
a.set_xlabel("susceptibility S at 100 nm")
b.set_xlim(60, 260)
b.set_xlabel("closure diameter D$_\\Delta$ (nm)")
b.tick_params(axis="y", length=0)
a.set_title("Marine below-cloud S(100) all ≥ 0.5", loc="left")
b.set_title("D$_\\Delta$ spans 80–176 nm", loc="left")
a.set_ylim(-0.7, len(R) - 0.3)
for ax, letter in ((a, "a"), (b, "b")):
    ax.text(-0.05, 1.03, letter, transform=ax.transAxes, fontweight="bold", fontsize=10, ha="right", va="bottom")
h = [Line2D([], [], marker="o", ls="none", mfc=pal[k], mec=pal[k], ms=5.5, label=k) for k in order_reg]
h += [Line2D([], [], marker="o", ls="none", mfc="0.4", mec="0.4", ms=5.5, label="below-cloud pairing"),
      Line2D([], [], marker="D", ls="none", mfc="white", mec="0.4", mew=1.3, ms=5, label="in-cloud CVI pairing")]
fig.legend(handles=h, loc="lower left", ncol=3, fontsize=7, handletextpad=0.2, columnspacing=1.2,
           bbox_to_anchor=(0.13, -0.11), frameon=False)
Path(a_.out).parent.mkdir(parents=True, exist_ok=True)
fig.savefig(a_.out)
print("Saved", a_.out)
