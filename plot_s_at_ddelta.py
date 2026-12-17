#!/usr/bin/env python
"""Susceptibility at the closure diameter, S(D_Delta), vs D_Delta for every source whose quicklook has a crossing.

    python plot_s_at_ddelta.py                       # all results/**/*_quicklook.csv
    python plot_s_at_ddelta.py --exclude uhsas fims   # extra regexes to skip

For each quicklook table (written by `arm_ena_nd_pnsd.py quicklook`, columns D_nm, S, S_lo, S_hi, delta_dex):
  * D_Delta = cutoff where delta_dex (mean log Nd - mean log N(>D)) crosses zero, interpolated in log D;
  * S(D_Delta) = S interpolated to that cutoff; its interval is the fixed-cutoff day-block CI (S_lo, S_hi)
    interpolated the same way (it does not include the uncertainty of D_Delta itself);
  * the D_Delta interval is read from the matching quicklook .txt where one exists.
The tables are the ones on disk: re-run the quicklook with the synthesis settings first if they were overwritten.
Quality (alpha) and the instrument used per source follow the synthesis (SOURCES below).
Writes figures/synthesis/s_at_ddelta.png and results/s_at_ddelta.csv.

If results/source_ntot.csv exists (python source_ntot.py), a separate figure, figures/synthesis/s_ddelta_vs_ntot.png,
shows S(100 nm) and D_Delta against the median total aerosol number of each source (hollow where the size distribution
starts at >= 50 nm, so N_total is not a true total; Spearman rho over robust + moderate sources with a true total).
The S-vs-D_Delta figure uses one marker size for all sources.
"""
import argparse
import glob
import os
import re

import numpy as np
import pandas as pd

# file-name regex -> (label, regime, method, quality); first match wins. Cloudnet sites with >= 100 good hours are
# 'moderate' (low: fewer hours, or Arctic sites where in-situ checks show Nd biased high). Quality as in the Synthesis sheet of
# docs/observation_options.xlsx (docs/ is not in git). Instrument choices follow the synthesis rows; the NDROP ground
# sites use the NDROP error screen as in the synthesis (quicklook --max-rel-err 0.5, files *_relerr_quicklook.*).
SOURCES = [
    (r"/ao2018_fog_clean_", "AO2018 fog (FSSP)", "Arctic", "Ship in situ", "slope only"),   # site review 2026-12-09: slope only - S 0.6-0.7 up to 150 nm, inside the CVI-residual CI; r 0.83-0.97; Nd/N100 0.49 vs 1.36 from the residuals (factor ~3 between droplet counts), so D_Delta (~170 nm) not usable; 67 h
    (r"/ao2018_cvi_residual_clean_", "AO2018 fog (residuals)", "Arctic", "Ship in situ", "slope only"),   # site review 2026-12-09: slope only - S 0.85 below 25 nm, 0.3-0.45 over 50-300 nm, S(100) 0.35 [0.11, 0.93], r 0.93 -> 0.75; Nd/N100 1.36 (N100 12, Nd 25 cm-3, very clean); D_Delta 56 [31, 116] nm depends on the Nd method: FSSP in the same fog gives Nd ~3x lower and D_Delta ~170 nm; one campaign, 15 days, 258 h, no robustness tests possible
    (r"/ao2018_cloudnet_clean_", "AO2018 (Cloudnet)", "Arctic", "Cloudnet", "parked"),   # Nd/N100 ~17; site review 2026-12-09: parked - 63 h; Nd/N100 ~17, no D_Delta crossing, S(100) -0.15; AO2018 in situ is the site entry
    (r"/activate_winter_quicklook", "ACTIVATE winter", "Marine", "Aircraft", "robust"),   # aircraft review 2026-12-09: S 0.84-1.15 over 50-200 nm, S(100) 1.13 [1.08, 1.29], r 0.95-1.0; D_Delta 80 [75, 85] nm, 70-88 across height, year, aerosol distance, sigma_w, coast/offshore and separation builds; Nd/N100 1.27, Nd > N_total 0%; S > 1 not explained by the updraft (OLS 1.16, given log sigma_w 1.13), plausibly precipitation scavenging lowering both Nd and below-cloud accumulation mode in cold-air outbreaks (low-Nd passes have a depleted accumulation mode); smoothed spectra and >= 60 s aerosol unchanged; D_Delta just below the SMPS-LAS merge (94 nm); 743 passes on 56 flights, 2020-22
    (r"/activate_summer_quicklook", "ACTIVATE summer", "Marine", "Aircraft", "robust"),   # aircraft review 2026-12-09: S ~0.6-0.7 up to 100 nm, falling to ~0.2 at 300 nm; r 0.6-0.8 below 100 nm, 0.35-0.6 above 150 nm; Nd/N100 0.98, Nd > N_total 0%; 206 passes
    (r"/ace-ena_aircraft_quicklook", "ACE-ENA", "Marine", "Aircraft", "robust"),   # aircraft review 2026-12-09: S 0.45-0.55 over 10-150 nm, S(100) 0.54 [0.31, 0.69], r up to 0.9 at 100 nm; D_Delta 140 [114, 164] nm (105-176 across variants); Nd/N100 0.78, Nd > N_total 1%; agrees with ENA NDROP (S 0.43-0.51, D_Delta 179 nm); S likely a lower bound: each IOP alone gives higher S (winter 2018 up to ~0.9, summer 2017 0.6-0.8) - pooling seasons with different Nd at the same aerosol flattens the slope - and aerosol within 10 min / 20 km gives 0.6-0.7 vs 0.5 farther (median pairing 19 km, 21 min); sigma_w, smoothed spectra, >= 60 s aerosol unchanged; 579 passes on 33 flights, 2017-18; in-cloud CVI pairing 2026-12-09 (aircraft_cvi.py: CVI residuals / EF + isokinetic in-cloud FIMS, same pass, 2 min / 8.5 km): 152 passes on 22 flights, S(100) 0.72 [0.20, 0.93], D_Delta 112 [96, 129] nm; on the same passes the below-cloud build gives S(100) ~0.65, D_Delta 135 [106, 159] nm, so S is unchanged by the pairing (the subset, not the pairing, raises S) and in-cloud N(>100 nm) is 0.82x below-cloud (IQR 0.66-1.22, Spearman 0.70), lowering D_Delta ~20 nm; isokinetic-only misses half of N(>100) (D_Delta 74 nm), not used
    (r"/naames_aircraft_quicklook", "NAAMES", "Marine", "Aircraft", "moderate"),   # aircraft review 2026-12-10: S(100) 0.52 [-0.13, 0.76], 0.27-0.52 over 50-200 nm, r 0.55-0.75; 153 passes on 21 flights, 4 deployments 2015-17 (max 17 per flight); Nd/N100 ~1.0, Nd > N_tot 3%; S depends on the 2017 deployment: without 2017 S ~0-0.2 below 100 nm (negative near 50 nm), without 2015 or 2016 0.45-0.6; co-located rebuild (99 passes, 12 km / 3 min) S 0.65-0.8, r 0.85-1.0, but the 24 passes with aerosol <= 10 min / 20 km in the main build give S < 0 (small subset); D_Delta 105 [68, 134] nm, 71-126 across variants; spectra step near 100 nm at the SMPS-LAS join; S lower 100-300 m above base; no CVI at NAAMES
    (r"/camp2ex_aircraft_quicklook", "CAMP2Ex", "Marine", "Aircraft", "robust"),   # aircraft review 2026-12-10 (moderate -> robust): S(100) 0.72 [0.51, 0.89], 0.46-0.89 over 50-200 nm, r 0.95-0.99 over 30-300 nm; 71 passes on 20 flights (max 8); halves, height above base, slope given sigma_w, smoothed spectra, aerosol >= 60 s and farther aerosol all agree; co-located rebuild (41 passes, 13 km / 6 min vs 27 km / 12 min) S(100) ~0.5, same r and D_Delta (closer pairing does not raise S here); D_Delta 122 [103, 145] nm, 106-134 across variants; Nd/N100 ~0.8, Nd > N_tot 0%; caveats: S higher at sigma_w <= 0.6 m/s (~+0.2 near 100 nm), S 1.0-1.3 below ~40 nm (likely precipitation scavenging in the cleanest clouds; read S near D_Delta), aerosol spans clean marine and polluted regimes, so S partly reflects the contrast between them; inlet flag (InletFlag_LARGE) present, CVI pairing not tried
    (r"/oracles_aircraft_quicklook", "ORACLES", "Marine", "Aircraft", "moderate"),   # aircraft review 2026-12-10: S(100) 0.98 [0.62, 1.47], 0.91-1.05 over 50-200 nm, r 0.94-0.97; 160 passes on 22 flights (max 15); each year alone positive (~1.1 without 2017, ~0.7 without 2018); D_Delta 156 [117, 178] nm, 136-185 across variants; Nd/N100 ~0.6, Nd > N_tot 4%; S probably overstated: it shrinks with tighter pairing and cleaner spectra - smoothed 0.82, <= 100 m above base ~0.8, co-located rebuild (77 passes, 12 km / 5 min) ~0.8, aerosol <= 10 min / 20 km (39 passes) ~0.4, while 100-300 m above base gives ~1.4; likely 0.4-0.8 near D_Delta (smoke above cloud mixing down, so distant below-cloud aerosol tracks Nd loosely; a few very clean passes may inflate the slope); no CVI on the P-3 data
    (r"/socrates_aircraft_quicklook", "SOCRATES", "Marine", "Aircraft", "robust"),     # Southern Ocean, NSF/NCAR GV, CDP + wing UHSAS; aircraft review 2026-12-10 (moderate -> robust): S(100) 0.81 [0.49, 1.33], 0.46-1.04 over 50-200 nm, r 0.92-0.98 above 80 nm; 87 passes on 16 flights (max 12); both halves positive (0.8-1.25 / 0.25-0.9); co-located rebuild (53 passes, 13 km / 2 min) S ~0.75 at 100 nm, r ~0.95; D_Delta 100 [96, 107] nm, 88-114 across variants; Nd/N100 ~1.0, Nd > N_tot 5%; caveats: S ~1.0 at sigma_w <= 0.44 m/s vs ~0.5 above, higher <= 100 m above base, slope given sigma_w 0.25-0.7; wing UHSAS sizes at near-ambient RH (D_Delta may be biased high vs dry-sizing sites); in-cloud CVI pairing tried (aircraft_cvi.py, NCAR): residuals behind the CVI fine (cut 6.2 um catches 98% of droplets) but the wing UHSAS counts droplet fragments in cloud (in-cloud N(>150 nm) 2.6x, N(>200) 4.3x below-cloud), so no usable interstitial; not used
    (r"/cset_aircraft_quicklook", "CSET", "Marine", "Aircraft", "robust"),             # NE Pacific Sc-Cu, NSF/NCAR GV, CDP + wing UHSAS; aircraft review 2026-12-10 (moderate -> robust): S(100) 0.69 [0.50, 0.84], 0.53-0.75 over 50-200 nm, r 0.94-0.995; 104 passes on 15 flights (one flight 24, but halves agree); height above base, slope given sigma_w, smoothed spectra, aerosol >= 60 s and farther aerosol agree; co-located rebuild (67 passes, 12 km / 2 min) follows the main build; D_Delta 111 [95, 128] nm, 94-131 across variants; caveats: S ~0.9 at sigma_w <= 0.3 m/s vs ~0.6 above; UHSAS from 60 nm, Nd > N_tot in 29% of passes; wing UHSAS sizes at near-ambient RH (used as is), so D_Delta may be biased high relative to dry-sizing sites (S less affected); no CVI at CSET
    (r"/vocals_aircraft_quicklook", "VOCALS-REx", "Marine", "Aircraft", "moderate"),     # SE Pacific Sc, NSF/NCAR C-130, CDP + PCASP (>= 120 nm: no S(100)); aircraft review 2026-12-10: S 0.8 -> 0.5 over 120-300 nm, r 0.85-0.96; 286 passes on 14 flights (evenly spread); co-located rebuild (169 passes, 12 km / 2 min), halves and height bins agree; limited by the PCASP: N(>D) from 120 nm (no S(100), no Nd/N100), spectra steps near 170 and 270-280 nm (likely PCASP range boundaries; S and r jump near 270 nm); D_Delta 173 [162, 185] nm sits at the first step, 166-221 across variants (221 from the 24 nearest-aerosol passes); CVI recorded only a total count, no in-cloud pairing
    (r"/cirpas_mase1_clr10_quicklook", "MASE I", "Marine", "Aircraft", "moderate"),   # added 2026-12-15: CIRPAS Twin Otter, summer Sc off California (Sorooshian et al. 2018 data set, figshare 5099983 v11; cirpas_reader.py, --format cirpas --clear-nd 10); MASE I July 2005, CASF + SMPS 10-807 nm; after SMPS QC (inversion floor below 22 nm dropped, 341 scans > 2x CPC dropped; spectrum from 23 nm) 103 passes on 7 flights, median Nd 250, N(>100) 220 cm-3, aerosol 20 min / 15 km; S(100) 0.73 [0.49, 2.35], D_Delta 100 [65, 139] nm; --clear-nd 1: 1 pass (drizzle/haze > 2 um below Sc removed the below-cloud scans)
    (r"/cirpas_mase2_clr10_quicklook", "MASE II", "Marine", "Aircraft", "parked"),   # added 2026-12-15: CIRPAS Twin Otter, summer Sc off California (Sorooshian et al. 2018 data set, figshare 5099983 v11; cirpas_reader.py, --format cirpas --clear-nd 10); MASE II July 2007, CASF + SMPS 10-807 nm; 55 passes on 5 flights, median Nd 70, N(>100) 57 cm-3, aerosol 17 min / 20 km; S(100) 0.95 [0.29, 4.92], D_Delta 101 [93, 117] nm; after SMPS QC (111 scans > 2x CPC dropped) 52 passes on 3 flights, S(100) 1.18 [0.74, 15.5], D_Delta 97 nm -> parked
    (r"/cirpas_e-peace_clr10_quicklook", "E-PEACE", "Marine", "Aircraft", "moderate"),   # added 2026-12-15: CIRPAS Twin Otter, summer Sc off California (Sorooshian et al. 2018 data set, figshare 5099983 v11; cirpas_reader.py, --format cirpas --clear-nd 10); E-PEACE July-Aug 2011, CDP + SMPS 13-887 nm; 161 passes on 13 flights, median Nd 127, N(>100) 216 cm-3, aerosol 16 min / 18 km; SMPS QC (fill template < 34 nm masked, 66 scans > 2x CPC dropped): S(100) 0.51 [-0.43, 1.00], D_Delta 162 [126, 190] nm (before QC 0.41, 166 nm); --clear-nd 1: 65 passes, S(100) 0.39, D_Delta 184 nm
    (r"/cirpas_boas_clr10_quicklook", "BOAS", "Marine", "Aircraft", "moderate"),   # added 2026-12-15: CIRPAS Twin Otter, summer Sc off California (Sorooshian et al. 2018 data set, figshare 5099983 v11; cirpas_reader.py, --format cirpas --clear-nd 10); BOAS July 2015, FSSP + SMPS 17-914 nm; SMPS QC (fill template < 33 nm masked, 86 scans > 2x CPC dropped): 78 passes on 11 flights, median Nd 138, N(>100) 189 cm-3, aerosol 10 min / 23 km; S(100) 0.65 [0.04, 1.42], D_Delta 141 [132, 153] nm (before QC 0.64, 145 nm)
    (r"/cirpas_nice_clr10_quicklook", "NiCE", "Marine", "Aircraft", "moderate"),   # added 2026-12-17: CIRPAS Twin Otter, summer Sc off California (Sorooshian et al. 2018 data set, figshare 5099983 v11; cirpas_reader.py, --format cirpas --clear-nd 10); NiCE July 2013, CASF 2-50 um with LWC from the CASF bins (no PVM in this campaign), SMPS after QC (fill template, 21 bins dropped, kept 27.4-887 nm; integral / CPC 1.06, 595 scans > 2x CPC dropped); 118 passes on 7 flight days, median Nd 187, N(>100) 174 cm-3, aerosol 14 min / 25 km; S(100) 0.86 [0.23, 1.20], D_Delta 113 [98, 141] nm; few flights (7), so moderate
    (r"/dycoms-ii_aircraft_pcasp_maxnd_quicklook", "DYCOMS-II", "Marine", "Aircraft", "moderate"),   # added 2026-12-17 (ncar_reader.py, --format ncar --ncar-cloud-probe fssp --ncar-aerosol-probe pcasp): NSF/NCAR C-130, Sc off California July 2001, 10 research flights (EOL 68.070); FSSP-100 per channel (CS100_LPI, 2-50 um), pod PCASP CS200_RPO 95-2793 nm at ambient RH; 174 passes on 11 flight days, median Nd 151, N(>100) 181, N(>150) 137 cm-3; S(100) 0.79 [0.57, 1.92], S 0.68-0.79 over 100-250 nm; crossing between ~100 and 150 nm but only 59 % of resamples cross above the 95 nm probe edge -> D_Delta not usable; 2026-12-17 rebuild with --max-nd 3000 (dycoms_maxnd.sh): 60 single FSSP seconds > 3000 cm-3 (up to ~10^6, spread over 8 flight days) had inflated 14 pass means to 1e3-9e5 cm-3 (RF03 2001-07-13 most); without them all 174 passes stay, Nd max 393, median 148; S(100) 0.78 [0.58, 0.99], D_Delta 139 [118, 164] nm with 100 % of resamples crossing -> D_Delta usable, slope only -> moderate (PCASP at ambient RH may read high, as at CAESAR and RACORO, so D_Delta may be biased high; night flights RF08-10 cross 00 UTC, so the flight-day bootstrap has 11 days for 10 flights)
    (r"/rico_aircraft_pcasp_quicklook", "RICO", "Marine", "Aircraft", "low"),   # added 2026-12-17 (ncar_reader.py, --format ncar --ncar-cloud-probe fssp --ncar-aerosol-probe pcasp): NSF/NCAR C-130, trade cumulus off Antigua Dec 2004-Jan 2005, 19 research flights (EOL 87.050); FSSP-100 per channel (CS100_LPC, 2-50 um), wing PCASP CS200_RWO from 132 nm (FirstBin 6 of the AS200 table); 110 passes on 16 flight days, median Nd 68, N(>130) ~33 cm-3: Nd > N(>D) over the whole PCASP range, crossing below ~130 nm -> no D_Delta; S 0.31 [-0.12, 0.75] at 130 nm, 0.26 at 150, 0.13-0.36 to 250 nm
    (r"/tcap_aircraft_quicklook", "TCAP", "Marine", "Aircraft", "moderate"),   # added 2026-12-11 (tcap_reader.py, --format tcap): G-1 Feb 2013 off Cape Cod, CDP + UHSAS (62-1000 nm, isokinetic; per-bin counts converted, STP/ambient not stated), IWG1 position, no met yet; 75 passes on 8 flights, S(100) 1.12 [0.05, 2.08], D_Delta 188 [162, 227] nm; aerosol median 35 km / 15 min from the pass (two-column design); co-located 20 km / 15 min: 19 passes / 6 flights, S(100) 1.22 [0.29, 2.18], D_Delta 198 [175, 232] nm; 15 km: 17 passes, 1.15, 202 nm (stable but few passes); July 2012 has only the PCASP (from 142 nm) and gives 3 passes on 1 flight, not used
    (r"/atom_aircraft_relaxed_quicklook", "ATom", "Marine", "Aircraft", "low"),   # added 2026-12-11 (atom_reader.py, --format atom --seg-min 5 --max-above-base 500): NASA DC-8, 4 deployments 2016-2018, remote oceans 53S-65N; Nd = CAPS 1-50 um count in liquid cloud (no per-bin droplet spectrum or LWC public; clear-air count p90 ~1 cm-3), aerosol = 60-s merged AMP spectrum (cloud-indicator screened, STP -> ambient), 35 km / 4 min from the pass (profiles); relaxed: 54 passes on 28 flights after dropping 452 all-zero aerosol records (was 59; S and D_Delta unchanged), median Nd 51, N(>100) 128 cm-3, S(100) 0.38 [0.20, 0.85], D_Delta 167 [154, 179] nm; default windows (10 s, 300 m): 18 passes / 14 flights, S(100) 0.26 [-0.02, 0.65], D_Delta 175 [133, 204] nm
    (r"/acapex_aircraft_uhsas_quicklook", "ACAPEX", "Marine", "Aircraft", "low"),   # aircraft review 2026-12-10: S(100) 0.72 [-0.28, 1.25] rests on one flight: 2015-02-19 gives 34 of 86 passes, ~20 of them sharing one below-cloud aerosol sample (N100 ~32 cm-3, Nd 15-29); without it (52 passes, 13 flights) S(100) -0.11 [-0.66, 0.93], r -0.2 to 0.2 over 90-150 nm; the step in S and r near 115 nm is that flight's spectrum; D_Delta stable: 146 [88, 181] nm, 141 [84, 201] without 2015-02-19, 106-169 across variants; co-located rebuild (37 passes, 12 km / 6 min) S 0.8-0.95, also dominated by 2015-02-19; halves of the flights disagree in sign; UHSAS from 60 nm (Nd > N_tot in 17% of passes); the older acapex_aircraft.nc (pre-filter code) reads ~1.5x lower per flight, not used; no inlet state in the merged file (inletcvi_inlet_selector empty), so no in-cloud CVI pairing
    (r"/caesar_aircraft_relaxed_quicklook", "CAESAR", "Arctic", "Aircraft", "moderate"),   # added 2026-12-16 (ncar_reader.py, --format ncar --ncar-aerosol-probe uhsas --seg-min 5 --max-above-base 500): NSF/NCAR C-130, Arctic cold-air outbreaks Feb-Apr 2024 (66-82 N), research flights RF01-07, RF09, RF10 (EOL 638.001; RF08 not in the order; ferry/test flights left out); CDP CONCD_LWI 2-50 um, UHSAS CUHSAS_WYO 61-986 nm; relaxed: 86 passes on 9 flights, median Nd 70, N(>100) 68 cm-3, aerosol 4 min / 23 km; S(100) 0.98 [0.68, 1.48], D_Delta 89 [69, 109] nm; default windows (10 s, 300 m): 31 passes, S(100) 0.84 [0.10, 1.24], D_Delta 94 [71, 118] nm; wing PCASP (CS200_RWO, ambient RH): N(>100) 86 vs 60 cm-3, D_Delta 154 nm - likely humidity growth on the wing
    (r"/acme-v_aircraft_pcasp_quicklook", "ACME-V", "Arctic", "Aircraft", "moderate"),   # aircraft review 2026-12-10: S(100) 0.54 [-0.16, 0.95], r ~0.9 up to 170 nm; co-located rebuild (57 passes, 9 km / 5 min) S ~0.8 at 100 nm, r ~0.75; UHSAS variant (30 passes) ~0.3; 88 passes on 19 flights, no flight dominates (max 14); D_Delta 104 [96, 133] nm, 95-124 across variants, near the PCASP lower edge (95 nm) but the UHSAS variant (from 60 nm) crosses at the same diameter; S meaningful only near D_Delta (~100-170 nm): above ~180 nm S drops to -0.2 and r to -0.7 (few large particles in Arctic summer, noisy PCASP N(>200)); first vs second half of flights ~0.48 vs ~0; Nd > N(>95 nm) in 49% of passes; no CVI on the G-1 at ACME-V; 2026-12-17 PCASP check (after CAESAR/RACORO showed PCASPs ~1.4-1.5x high): UHSAS build 30 passes / 8 days, S(100) 0.33 [-0.25, 0.94], D_Delta 97 [63, 129] nm vs PCASP 104 nm, delta(100) -0.01 vs +0.01 dex -> no PCASP excess here, PCASP build kept (3x the passes)
    (r"/hi-scale_aircraft_mergedaerosolsd_quicklook", "HI-SCALE", "Continental", "Aircraft", "moderate"),   # aircraft review 2026-12-10: S near zero, S(100) 0.07 [-0.26, 0.19], 0.04-0.08 over 50-200 nm, consistent with an updraft-limited polluted continental regime (N100 ~590 vs Nd ~350 cm-3, Nd/N100 0.56); D_Delta 152 [115, 210] nm, 136-183 across variants; co-located rebuild (aircraft_colocate.py, 20 km / +-15 min: 54 passes, aerosol median 10 km / 7 min vs 24 km / 20 min) gives the same S and D_Delta with higher r at small D; S not stable: first vs second half of flights +0.15-0.25 vs -0.1 to -0.3, 3 of 13 flights give ~70% of 103 passes, 100-300 m above base gives S <= 0, sigma_w <= 0.75 m/s gives 0.2-0.25 vs ~0.05 above; in-cloud CVI pairing not usable (CVI cut 12 um misses ~70% of droplets, too few in-cloud isokinetic seconds)
    (r"/cacti_aircraft_mergedaerosolsd_quicklook", "CACTI", "Continental", "Aircraft", "robust"),   # aircraft review 2026-12-10: S(100) 0.27 [-0.13, 0.56], 0.05-0.39 over 50-200 nm, r 0.5-0.75; 118 passes on 16 flights (max 18); halves agree (~0.3-0.5 up to 200 nm); PCASP and default variants agree; D_Delta 142 [122, 156] nm, 124-161 across variants; Nd/N100 ~0.5; S likely a lower bound: the co-located rebuild (61 passes, 11 km / 6 min vs 27 km / 18 min) gives S 0.7-0.95 over 55-150 nm with r 0.95-1.0, and the main build on the same passes (43) gives S(100) 0.46 [-0.30, 0.94] - about half the difference is the pass subset, half the closer pairing (orographic convection, aerosol varying over tens of km); D_Delta unchanged (143 nm on the subset); merged file has CVI inlet state but no raw FIMS downloaded (no in-cloud pairing yet)
    (r"/racoro_aircraft_quicklook", "RACORO", "Continental", "Aircraft", "robust"),   # added 2026-12-15 (racoro_reader.py, --format racoro --racoro-aerosol dma --clear-nd 10): CIRPAS Twin Otter over SGP, Jan-Jun 2009, boundary-layer liquid cloud; CAS 2-50 um (README_CASF table; Nd / merged CAS total 1.02, CAS LWC / PVM 0.90), Collins DMA 12-581 nm (dN/dlogDp; integral / CPC>10 nm 0.90), position and PVM from the Comstock merged files; 199 passes on 26 flights, median Nd 359, N(>100) 393 cm-3, aerosol 21 min / 24 km from the pass; S(100) 0.83 [0.29, 1.06], D_Delta 111 [94, 128] nm; PCASP build (100-2243 nm): 224 passes, D_Delta 154 [136, 175] nm, S(100) undefined (PCASP from 106 nm); DMA/PCASP difference settled with the CCN counter (racoro_ccn_check.py, 2026-12-17): DMA gives kappa ~0.10 steady from 0.2 to 0.6 % SS (D_c 162 -> 82 nm), PCASP gives 0.06 -> 0.02 (counts 1.44x the DMA at 150 nm); DMA integral / CN 0.92 -> DMA build kept, quality raised to robust
    (r"/chaps_aircraft_quicklook", "CHAPS", "Continental", "Aircraft", "low"),   # added 2026-12-11 (chaps_build.py): G-1 June 2007 Ponca City, cumulus humilis; CAS 2-50 um (bins = tot N) + Wang DMA 17-410 nm; no position in public files, so pairing by flight-guide leg: in-cloud passes in ic legs with the clear-air mean of the bc leg on the same track (~25 min apart); 62 passes on 4 flights (11, 20, 23, 25 June), aerosol shared within a track (~8 independent spectra); S(100) 0.58 [0.32, 2.62], D_Delta 163 [142, 180] nm; PCASP/DMA N(>100) 0.71 (0.64-0.84 by flight); PCASP build: S(100) 0.67 [0.39, 2.04], D_Delta 152 [128, 175] nm
    (r"/goamazon_aircraft_fims_quicklook", "GoAmazon", "Continental", "Aircraft", "moderate"),   # FIMS 16-400 nm (PCASP starts at 95 nm: S(100) at its edge; UHSAS reads 0.25x the other probes; aircraft review 2026-12-10: S ~1 over 60-150 nm, S(100) 0.93 [0.14, 1.70], r 0.95-1.0 above 60 nm; S and r negative below 50 nm (fresh small particles, Manaus plume; read S above ~60 nm only); 51 passes on 20 flights (max 8); PCASP variant ~0.75; D_Delta 148 [129, 164] nm, 147-151 across variants; aerosol 18-29 km / 18 min, co-located rebuild < 20 passes; seasonal split (goamazon_wet.nc / goamazon_dry.nc, subsets of this build): wet Feb-Mar 31 passes / 10 flights S(100) 0.53 [-2.66, 1.55], dry Sep-Oct (burning) 20 passes / 10 flights S(100) 0.09 [-0.76, 1.01], D_Delta 147 and 148 nm; the combined S is higher than either season, so it rests largely on the contrast between the clean wet and smoky dry season (Nd and aerosol both higher in the dry season); within-season S is too uncertain to plot, seasons kept in the notes and on the review page only; no inlet state in the merged file (inletcvi missing; ARM Live download pending)
    (r"/arm-graciosa_nddiag_corrected_quicklook", "ENA (Cloudnet, SMPS)", "Marine", "Cloudnet", "parked"),    # excluded: 2026 Nd/N100 swings 0.3-4.9 month to month at the same aerosol, no NDROP after Jul 2025 to check; ENA via NDROP; Nd corrected 2026-12-09 (radiometer days, lowest liquid layer, x (L_cov/LWP)^2; cloudnet_nd_diagnostics.py)
    (r"/arm-sgp_nddiag_corrected_quicklook", "SGP (Cloudnet)", "Continental", "Cloudnet", "parked"),        # addendum (site review 2026-12-08): S(D >= 100 nm) matches NDROP, but Nd ~6x NDROP (Nd > N_total in 38% of hours) puts D_Delta far too low; Nd corrected 2026-12-09 (radiometer days, lowest liquid layer, x (L_cov/LWP)^2; cloudnet_nd_diagnostics.py)
    (r"/ena_stitched_no2025_quicklook", "ENA", "Marine", "Ground NDROP", "robust"),   # site review: S 0.43-0.51 over 50-200 nm, r ~0.8, D_Delta 171-184 nm across all variants; SMPS where available, else UHSAS x overlap ratio(D) (aerosol_overlap.py: r 0.95 at 100 nm, same S on shared hours); 2025 dropped (Nd/N100 0.18 vs 0.27-0.60, NDROP inputs MWRRET 1.46 / ARSCL 1.7); 771 h
    (r"/ena_2014_2023_uhsas_relerr_quicklook", "ENA (UHSAS)", "Marine", "Ground NDROP", "parked"),   # part of the stitched ENA entry
    (r"/ena_2022_2026_smps_relerr_quicklook", "ENA (SMPS 2022-26)", "Marine", "Ground NDROP", "parked"),   # part of the stitched ENA entry; alone 231 h, S(D) changes sign above 150 nm, driven by 2025
    (r"/sgp_2016_2025_smps_relerr_quicklook", "SGP", "Continental", "Ground NDROP", "robust"),   # site review 2026-12-08: D_Delta 182-199 nm across cloud-fraction, year and regime variants; S weak (<= 0.2), rises with D and with stricter cloud fraction
    (r"/lasic_2016_2017_smps_quicklook", "LASIC (SMPS)", "Marine", "Ground NDROP", "robust"),   # site review: S(D) stable across cloud fraction, year and coupling, SMPS and UHSAS agree, r > 0.93; D_Delta poorly defined (offset within +-0.1 dex over 30-110 nm, 34-87 nm across variants) and Nd > N_total in 28% of hours in both seasons (not smoke-season specific)
    (r"/lasic_2016_2017_uhsas_quicklook", "LASIC (UHSAS)", "Marine", "Ground NDROP", "parked"),   # agrees with the SMPS build; SMPS kept
    (r"/epc_2023_2024_smps_relerr_quicklook", "EPCAPE pier", "Marine", "Ground NDROP", "robust"),   # site review: r > 0.9 above 60 nm, S ~1.0 over 80-180 nm, cf threshold matters only below 50 nm; D_Delta 157 [142,173] nm; cleanest closure (Nd/N100 0.72, Nd > N_total 2%); 79% coupled, decoupled hours (53 h) give lower S; short record (78 days, mostly Mar-Sep 2023), hence wide CI
    (r"/epcape_soledad_hourly_quicklook", "EPCAPE Mt Soledad", "Marine", "Ground in situ", "parked"),   # parked 2026-12-09: aerosol from clear-air SEMS scans ~2 h from the cloud (the SEMS files do not mark the CVI); pre-cloud scans only give S(100) 0.05, D_Delta 62 nm, no better; FM-120 Nd agrees with the pier NDROP (ratio 0.97, r 0.74, 26 shared h). In-cloud (Virtanen-style) pairing tried with the Petters SMPS (doi:10.5439/2438498, cvi_flag per scan; epcape_cvi_build.py): residuals are not EF-corrected (residual N / FM-120 droplets > 9 um = 10.4, IQR 6.7-15, Spearman 0.58, 198 h) and in cloud the inlet was almost always the CVI (2092 CVI vs 361 isokinetic scans, total in only 3-4 h); needs the CVI enhancement factor and in-cloud isokinetic periods from the EPCAPE team (Petters, Russell) - then --ef and --component total
    (r"/puijo", "Puijo", "Boreal", "Ground in situ", "robust"),
    (r"/pallas", "Pallas", "Boreal", "Ground in situ", "robust"),
    (r"/zeppelin_insitu", "Zeppelin", "Arctic", "Ground in situ", "robust"),   # Virtanen et al. 2025 file (synthesis entry)
    (r"/zeppelin_gcvi_residual_quicklook", "Zeppelin (GCVI residual)", "Arctic", "Ground in situ", "parked"),  # own build, Nd processing check
    (r"/zeppelin_gcvi_fm120_quicklook", "Zeppelin (FM-120)", "Arctic", "Ground in situ", "parked"),  # FM-120 misses droplets < 3.5 um
    (r"/hyytiala_nddiag_corrected_no2022_quicklook", "Hyytiala", "Boreal", "Cloudnet", "robust"),   # site review 2026-12-09: S 0.48-0.60 over 50-200 nm, S(100) 0.60 [0.50, 0.69], r > 0.9 above 35 nm; S below ~50 nm less certain (lower for coupled hours and depends on the cloud_frac threshold), full profile kept; D_Delta 126 [117, 132] nm, 103-135 across variants; coupled and decoupled agree above 70 nm (30% coupled); Nd/N100 0.78, Nd > N_total 3%; effectively 2023-25; 2022 dropped (Nd/N100 1.4 vs 0.7-0.8 even on radiometer days; LWP from the radar Apr-Nov 2022); generated 2014 der not used; Nd corrected (radiometer days, lowest liquid layer, x (L_cov/LWP)^2; cloudnet_nd_diagnostics.py)
    (r"/kenttarova_cloudnet_quicklook", "Kenttarova", "Boreal", "Cloudnet", "moderate"),   # site review 2026-12-09: S flat 0.4-0.5 (S(100) 0.51 [0.18, 0.71]), r 0.8-0.93; coupled hours (47 h) give 0.6-0.85, matching Pallas in situ (0.83-1.0, 2005-15; the station at 565 m samples low, coupled cloud); base <= 901 m 0.52 vs > 901 m 0.19; D_Delta 113 [84, 136] nm vs Pallas 152; Nd/N100 0.90 vs Pallas 0.68; controlling for LWP S(100) 0.38, r(logNd, logLWP) 0.52; no microwave radiometer: LWP (hence Nd) from the RPG-FMCW-94 passive channel, uncorrected build; only 143 h (2023): Cloudnet has no Kenttarova der in 2024 and the Pallas total DMPS in EBAS ends 2025-01-03, so 2023 is the only overlap - 2025-26 Cloudnet (402 days) needs newer Pallas DMPS (FMI / next EBAS submission); the 2015-19 Kenttarova categorize (122 days, METEK MIRA-35, no radiometer) has no LWP, so no Cloudnet Nd overlaps the Pallas twin-inlet (to 2015) or PaCE probe years - no direct in-situ check possible (kenttarova_insitu_check.py ready if FMI has 2023+ in-situ Nd)
    (r"/norunda_cloudnet_nofault_quicklook", "Norunda", "Boreal", "Cloudnet", "robust"),   # site review 2026-12-09: robust leaning moderate; S 0.4 (10 nm) -> 0.85 (110 nm) -> 0.5 (300 nm), S(100) 0.84 [0.65, 0.98], r > 0.9 above 40 nm; stable over cloud_frac (above 50 nm), every year, coupled/decoupled (28% coupled) and the LWP screen; 1587 h on 478 days, 2019-25; D_Delta 174 [167, 180] nm (161-182 across variants) but uncertain: no microwave radiometer, LWP (hence Nd) from the RPG-FMCW-94 passive channel, not correctable and no in-situ check (no Pallas twin-inlet data in EBAS after 2015); Nd/N100 0.35 vs 0.78 at Hyytiala suggests Nd low, D_Delta likely closer to the susceptibility peak (~110 nm); May 2024-Jun 2025 dropped (between the two radar gaps Nd/N100 1.6-18 vs 0.2-0.6; site_timeseries_qc.py); uncorrected build (radiometer screen would remove all hours)
    (r"/mace-head_nddiag_corrected_quicklook", "Mace Head", "Marine", "Cloudnet", "moderate"),   # site review 2026-12-09: S flat 0.42-0.54 over 50-200 nm, S(100) 0.54 [0.32, 0.66], r > 0.93 up to 150 nm; D_Delta 110 [85, 147] nm, 106-166 across variants; S roughly halves at cloud_frac >= 0.7 (114 h); 73 days, spring 2012 dominates; LCL for only 52 h (12% coupled); Nd/N100 0.73, Nd > N_total 7%; der generated from categorize 2008-12; the 2020-21 portal der has Nd ~4.7x too high for the same aerosol (excluded) - revisit with the SMPS data promised by D. Ceburnis; Nd corrected (radiometer days, lowest liquid layer, x (L_cov/LWP)^2; cloudnet_nd_diagnostics.py)
    (r"/maido_nddiag_corrected_quicklook", "Maido", "Marine", "Cloudnet", "parked"),                    # mountain site; Nd > N_total in ~56% of hours; Nd corrected 2026-12-09 (radiometer days, lowest liquid layer, x (L_cov/LWP)^2; cloudnet_nd_diagnostics.py); site review 2026-12-09: parked - 21 h; mountain site, Nd/N100 8.3, Nd > N_total 52%; no D_Delta crossing
    (r"/ny-alesund_nddiag_corrected_quicklook", "Ny-Alesund", "Arctic", "Cloudnet", "low"),   # site review 2026-12-09: D_Delta 29 [19, 36] nm far too small (Zeppelin in situ 64 nm): Nd 186 vs N100 76 cm-3 (Nd/N100 2.67), Nd > N_total in 36% of hours, so Cloudnet Nd biased high (~1.5-2x); S 0.37-0.52 over 50-200 nm, S(100) 0.50 [0.24, 0.71], r 0.85-0.94 above 100 nm, matching the parked in-situ builds (0.5-0.65), below Zeppelin robust (0.85); S 1.0-1.2 at cloud_frac >= 0.7 (76 h); 4% coupled (bases ~1000 m); 297 h on 110 days, 2017-25; cross-check only, Zeppelin in situ is the site entry; Nd corrected (radiometer days, lowest liquid layer, x (L_cov/LWP)^2; cloudnet_nd_diagnostics.py)
    (r"/arm-oliktok_nddiag_corrected_quicklook", "Oliktok", "Arctic", "Cloudnet", "parked"),   # Nd corrected 2026-12-09 (radiometer days, lowest liquid layer, x (L_cov/LWP)^2; cloudnet_nd_diagnostics.py); site review 2026-12-09: parked - 17 h, Nd/N100 ~10, Nd > N_total in ~94% of hours; too few hours for a review page
    (r"/mosaic_cloudnet_smps_quicklook", "MOSAiC (Cloudnet, SMPS)", "Arctic", "Cloudnet", "parked"),   # Nd > N_total in 22% of hours; site review 2026-12-09: parked - 44 h; S(100) -0.20, D_Delta 52 nm; legacy lwc files give LWP in g m-2 (Nd correction not applied)
    (r"/arm-andoya_nddiag_corrected_quicklook", "Andoya (Cloudnet)", "Arctic", "Cloudnet", "parked"),   # Nd > N_total in 95% of hours; generated 2020 der not used; Nd corrected 2026-12-09 (radiometer days, lowest liquid layer, x (L_cov/LWP)^2; cloudnet_nd_diagnostics.py); site review 2026-12-09: parked - 22 h; Nd > N_total in 95% of hours; no D_Delta crossing; S(100) 0.44 [-0.87, 1.61]
    (r"/arm-bankhead_nddiag_corrected_quicklook", "Bankhead", "Continental", "Cloudnet", "low"),   # site review 2026-12-09: too few measurements - 105 h on 47 days (2025-02 to 2026-06), ~56 h in Dec 2025-Jan 2026; revisit as BNF continues; polluted pattern like Leipzig: S -0.25 below 30 nm, ~0 at 40-100 nm, 0.4-0.45 at 150-250 nm (r -0.9 -> +0.9), CI +-0.5; D_Delta 109 [89, 130] nm (60-132 across variants), Nd/N100 1.04, Nd > N_total 26%; LCL for 37 h; Nd corrected (radiometer days, lowest liquid layer, x (L_cov/LWP)^2; cloudnet_nd_diagnostics.py)
    (r"/lasic_cloudnet_smps_quicklook", "LASIC (Cloudnet, SMPS)", "Marine", "Cloudnet", "parked"),   # 8 h with cloud_frac >= 0.5; site review 2026-12-09: parked - 8 h with cloud_frac >= 0.5, no lwc files; LASIC via NDROP
    (r"/cabauw_nddiag_corrected_quicklook", "Cabauw", "Continental", "Cloudnet", "low"),   # site review 2026-12-09 (was moderate): S -0.6 at small D (r -0.8) rising to ~0 above 150 nm; decoupled hours (76%) stay at -0.5 to -0.2, coupled hours (42 h) give S rising to 1.0-1.2 at 100-150 nm - surface aerosol reaches the cloud only when coupled; a longer build could make the coupled subset usable; D_Delta 236 [210, 260] nm, Nd/N100 0.27; 177 h, 2023-24; Nd corrected (radiometer days, lowest liquid layer, x (L_cov/LWP)^2; cloudnet_nd_diagnostics.py)
    (r"/granada_nddiag_corrected_quicklook", "Granada", "Continental", "Cloudnet", "low"),   # site review 2026-12-09 (was moderate): S ~0 within +-0.3 at all D (+0.15 at 20 nm, -0.1 at 100-150 nm), S(100) -0.01 [-0.38, 0.25]; consistent with very low susceptibility in a polluted, updraft-limited regime (N100 1231 cm-3, Nd/N100 0.18 - lowest of all sites; urban + Saharan dust), though not separable from noise with 164 h; coupled hours (38 h) not higher; years scatter around 0; D_Delta 206 [187, 228] nm; 41% of profiles on radar-LWP days removed (no radiometer); 164 h on 69 days, 2019-23; Nd corrected (radiometer days, lowest liquid layer, x (L_cov/LWP)^2; cloudnet_nd_diagnostics.py)
    (r"/palaiseau_nddiag_corrected_quicklook", "Palaiseau", "Continental", "Cloudnet", "parked"),   # Nd corrected 2026-12-09 (radiometer days, lowest liquid layer, x (L_cov/LWP)^2; cloudnet_nd_diagnostics.py); site review 2026-12-09: parked - 71 h on 49 days (2014-19); S ~0 to -0.1, r < 0 at all D, no D_Delta crossing up to 300 nm (Nd/N100 0.38); years contradict (without 2017 +0.8, without 2019 -0.3); 82% coupled, bases ~190 m
    (r"/schneefernerhaus_cloudnet_quicklook", "Schneefernerhaus", "Continental", "Cloudnet", "parked"),   # mountain site; Nd/N100 2-15, few hours; site review 2026-12-09: parked - 46 h; mountain site, Nd/N100 7.8, Nd > N_total 50%, D_Delta 16 nm
    (r"/bucharest_nddiag_corrected_quicklook", "Bucharest", "Continental", "Cloudnet", "low"),   # site review 2026-12-09 (was moderate): S -0.1 to -0.2 at all D, r -0.4 to 0; years disagree in sign (without 2024: +0.3 to +0.5, without 2025: -0.7), possibly an instrument/setup change between them - to check; coupled hours (75 h, 32%) give S 0.2-0.35 up to 150 nm, decoupled negative (surface aerosol not feeding the cloud); D_Delta 250 [227, 275] nm, Nd/N100 0.25; 237 h, 2024-25; Nd corrected (radiometer days, lowest liquid layer, x (L_cov/LWP)^2; cloudnet_nd_diagnostics.py)
    (r"/melpitz_nddiag_corrected_quicklook", "Melpitz", "Continental", "Cloudnet", "moderate"),   # site review 2026-12-09: moderate leaning robust, limited only by sample size (160 h on 52 days, Feb-Nov 2026; Cloudnet at Melpitz started 2026) - revisit as the record grows; S 0.37-0.60 over 50-200 nm, S(100) 0.55 [0.14, 0.75], r > 0.7 above 45 nm (~0 below 30 nm); D_Delta 170 [153, 189] nm, 164-175 across variants; cloud_frac >= 0.7 agrees above 50 nm; 9% coupled, decoupled = main; Nd/N100 0.47, Nd > N_total 1%; aerosol on site (EBAS DE0044R); Nd corrected (radiometer days, lowest liquid layer, x (L_cov/LWP)^2; cloudnet_nd_diagnostics.py)
    (r"/leipzig_nddiag_corrected_quicklook", "Leipzig", "Continental", "Cloudnet", "moderate"),   # site review 2026-12-09: polluted regime (median Nd 857, N100 911 cm-3, TROPOS urban-background TDMPS, EBAS DE0055B, on site); S < 0 below ~80 nm (local urban Aitken sources that do not reach cloud; stronger for coupled hours), S 0.10-0.15 above 150 nm with r 0.6-0.7 at 200-300 nm - expected behaviour for an updraft-limited regime; stable over years and cloud_frac; closure D_Delta 112 [101, 122] nm (106-119 across variants), Nd/N100 1.0, but S and r peak near 200 nm, which would need Nd ~2.5x lower (possible Cloudnet Nd bias in polluted cloud, no in-situ check) - open question; 699 h, 2012-16; Nd corrected (radiometer days, lowest liquid layer, x (L_cov/LWP)^2; cloudnet_nd_diagnostics.py)
    (r"/chilbolton_nddiag_corrected_quicklook", "Chilbolton", "Continental", "Cloudnet", "low"),   # site review 2026-12-09 (was moderate): weak signal, S 0.10-0.15 up to 100 nm and ~0 above 200 nm, S(100) 0.13 [-0.08, 0.27]; r 0.3-0.6 up to 100 nm but ~0 at 200-300 nm where D_Delta sits (216 [201, 234] nm), so D_Delta carries little information; Nd/N100 0.29; positive signal in subsets (cloud_frac >= 0.7: ~0.3 below 50 nm; coupled 58 h: 0.2-0.35; without 2006: 0.4-0.5), 2006 drives the weak main curve; 574 h on 104 days, 2006-10 (portal + generated der); EBAS GB0036R SMPS (Harwell, 49 km, rural like Chilbolton); Nd corrected (radiometer days, lowest liquid layer, x (L_cov/LWP)^2; cloudnet_nd_diagnostics.py)
    (r"/lindenberg_nddiag_corrected_quicklook", "Lindenberg", "Continental", "Cloudnet", "parked"),   # site review 2026-12-09: not kept - aerosol from EBAS DE0044R (Melpitz, 111 km) does not describe Lindenberg clouds: S 0.05-0.16 with the CI including 0 at every D (S(100) 0.11 [-0.05, 0.30]), r peaks 0.8 at 60 nm and falls to 0.25 near D_Delta; the same aerosol with Melpitz Cloudnet gives S 0.55; D_Delta 146 [136, 155] nm, Nd/N100 0.58; 1395 h, 2014-23; Nd corrected (radiometer days, lowest liquid layer, x (L_cov/LWP)^2; cloudnet_nd_diagnostics.py)
    (r"/juelich_nddiag_corrected_quicklook", "Juelich", "Continental", "Cloudnet", "moderate"),   # site review 2026-12-09 (was low): S 0.28-0.45 over 50-200 nm, S(100) 0.42 [0.25, 0.54], r > 0.8 above 60 nm; D_Delta 118 [108, 128] nm, 110-123 across variants; stable over 9 years (1141 h, 2012-15 and 2022-26); caveats: S falls sharply at cloud_frac >= 0.7 (negative below 60 nm, 0.15-0.18 at 150-200 nm; 270 h) and the aerosol is EBAS BE0007R (Vielsalm, 73 km, rural Ardennes vs industrial Rhineland) - back trajectories would help but out of scope for now; 13% coupled, decoupled = main; Nd/N100 0.92, Nd > N_total 8%; Nd corrected (radiometer days, lowest liquid layer, x (L_cov/LWP)^2; cloudnet_nd_diagnostics.py)
    (r"/munich_nddiag_corrected_quicklook", "Munich", "Continental", "Cloudnet", "parked"),   # site review 2026-12-09: not kept - aerosol from EBAS DE0043G (Hohenpeissenberg, 57 km, hilltop +447 m, often above the boundary layer) is too clean for the cloud-feeding air: N100 108 vs Nd 248 cm-3 (Nd/N100 1.96, Nd > N_total 12%), so D_Delta 73 [66, 79] nm is not meaningful; S 0.40-0.46 over 30-200 nm, r 0.8-0.9, but coupled hours (156 h) give S ~0-0.28; 706 h, 2017-23; Nd corrected (radiometer days, lowest liquid layer, x (L_cov/LWP)^2; cloudnet_nd_diagnostics.py)
    # Campina (Cloudnet + ATTO SMPS 60 m, MPI-C): not used (2026-12-09). Median profile LWP 523 g m-2 (radiometer; not drizzle-related: 506 vs 570 with/without Z >= -20 dBZ), Nd median ~10^4 cm-3, 66% of profiles > 3000 cm-3; profiles with LWP < 200 g m-2 give Nd ~278 but no hour reaches cloud_frac 0.5 in 2021-26 (67 h at 0.3, none in the ATTO F0 overlap Sep 2021 - May 2022). Amazon covered by GoAmazon.
]
SKIP = [r"pilot_", r"_median", r"_orig", r"_sza\d", r"/ena_2023_", r"pnsd_",
        r"_gen_quicklook"]   # builds with generated der (cloudnet_gen_der.py) are used only once SOURCES names them


def skipped(p, extra=()):
    """True if a quicklook path is left out: SKIP patterns, except a generated-der build that SOURCES names."""
    if any(re.search(s, p) for s in extra):
        return True
    src = next((s for s in SOURCES if re.search(s[0], p)), None)
    return not (src is not None and "_gen" in src[0]) and any(re.search(s, p) for s in SKIP)

REG_COL = {"Marine": "#1f77b4", "Marine CAO": "#17becf", "Boreal": "#2ca02c", "Arctic": "#9467bd", "Continental": "#d62728"}
MK = {"Ground NDROP": "o", "Ground in situ": "s", "Cloudnet": "^", "Aircraft": "D", "Ship in situ": "P"}
LABEL_OFF = {"Puijo": (-6, 6), "GoAmazon": (6, 6), "LASIC (SMPS)": (-6, -12), "Zeppelin": (6, 4), "Melpitz": (-6, -12),
             "AO2018 fog (FSSP)": (6, -2), "Norunda": (6, -10), "Pallas": (6, 4), "EPCAPE pier": (6, 6),
             "ACTIVATE summer": (-6, 6), "Hyytiala": (6, -10), "Kenttarova": (-6, -12), "ACE-ENA": (6, -2),
             "CACTI": (6, 4), "ACME-V": (6, -4), "SGP (Cloudnet)": (6, 4), "MOSAiC (Cloudnet)": (6, -10),
             "EPCAPE Mt Soledad": (6, 6), "Bankhead": (6, -10), "HI-SCALE": (-6, 6)}
NTOT_CSV = "results/source_ntot.csv"
HOLLOW_DMIN = 50.0                                   # nm: N_total from a size distribution starting above this is not a total


def msz(n):
    """Marker diameter (pt) from median N_total: ~4.6 at 30, 9 at 300, 13.6 at 3000 cm-3; 8 if unknown."""
    return 8.0 if not np.isfinite(n) else float(np.clip(4 + 4.5 * (np.log10(n) - 1.5), 3, 16))


QA = {"robust": 1.0, "moderate": 0.8, "slope only": 0.55, "Nd unverified": 0.55, "low": 0.3}


def crossing(d, y):
    """First zero crossing of y(d) from below, interpolated in log d; NaN if none."""
    ok = np.isfinite(y)
    d, y = d[ok], y[ok]
    for i in range(len(y) - 1):
        if y[i] <= 0 < y[i + 1] or y[i] >= 0 > y[i + 1]:
            f = y[i] / (y[i] - y[i + 1])
            return float(np.exp(np.log(d[i]) + f * (np.log(d[i + 1]) - np.log(d[i]))))
    return np.nan


def at(d, y, x):
    """y interpolated to x in log d; NaN outside the cutoffs where y exists (no clamping to the edge value)."""
    ok = np.isfinite(y)
    if ok.sum() < 2 or not d[ok].min() <= x <= d[ok].max():
        return np.nan
    return float(np.interp(np.log(x), np.log(d[ok]), y[ok]))


def txt_ci(csv, dd):
    """D_Delta 95% CI from the quicklook text output next to the table, if its D_Delta matches (within 3 nm)."""
    stem = csv[: -len("_quicklook.csv")]
    site = os.path.basename(os.path.dirname(csv))
    for c in (stem + "_quicklook.txt", os.path.join(os.path.dirname(csv), f"{site}_quicklook.txt")):
        if not os.path.exists(c):
            continue
        for line in open(c, encoding="utf-8", errors="replace"):
            m = re.match(r"D_Delta = ([\d.]+) nm\s+95% CI \[([\d.]+|nan), ([\d.]+|nan)\]", line)
            if m and abs(float(m.group(1)) - dd) <= 3:
                return float(m.group(2)), float(m.group(3))
    return np.nan, np.nan


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exclude", nargs="*", default=[], help="extra path regexes to skip")
    ap.add_argument("--out", default="figures/synthesis/s_at_ddelta.png")
    a = ap.parse_args()
    rows, seen, unmatched, srows, sseen = [], set(), [], [], set()
    for csv in sorted(glob.glob("results/**/*_quicklook.csv", recursive=True)):
        p = csv.replace("\\", "/")
        if skipped(p, a.exclude):
            continue
        src = next((s for s in SOURCES if re.search(s[0], p)), None)
        if src is None:
            unmatched.append(p)
            continue
        _, label, regime, method, quality = src
        if quality == "parked":                              # UHSAS where an SMPS/DMPS exists (SMPS preferred)
            continue
        if label in seen:
            print(f"  (second file for {label}, skipped: {p})")
            continue
        t = pd.read_csv(csv)
        d = t.D_nm.to_numpy(float)
        dd = crossing(d, t.delta_dex.to_numpy(float))
        s100 = at(d, t.S.to_numpy(float), 100.0)
        if label not in sseen:                               # all sources, crossing or not, for the N_total figure
            sseen.add(label)
            srows.append(dict(label=label, regime=regime, method=method, quality=quality, S100=s100,
                              S100_lo=at(d, t.S_lo.to_numpy(float), 100.0), S100_hi=at(d, t.S_hi.to_numpy(float), 100.0),
                              D_Delta=dd))
        if not np.isfinite(dd):
            print(f"  {label:24s} no D_Delta crossing ({p})")
            continue
        seen.add(label)
        dlo, dhi = txt_ci(csv, dd)
        rows.append(dict(label=label, regime=regime, method=method, quality=quality, file=p,
                         D_Delta=dd, D_lo=dlo, D_hi=dhi, S_at_D=at(d, t.S.to_numpy(float), dd),
                         S_lo=at(d, t.S_lo.to_numpy(float), dd), S_hi=at(d, t.S_hi.to_numpy(float), dd),
                         S100=s100, n=int(t.n.max())))
    if unmatched:
        print(f"  not used (other instruments, variants or unlisted): {', '.join(os.path.basename(u) for u in unmatched)}")
    nofile = [s[1] for s in SOURCES if not any(re.search(s[0], c.replace("\\", "/"))
                                               for c in glob.glob("results/**/*_quicklook.csv", recursive=True))]
    if nofile:
        print(f"  no quicklook table found for: {', '.join(nofile)}")
    r = pd.DataFrame(rows).sort_values("D_Delta")
    sr = pd.DataFrame(srows)
    have_nt = os.path.exists(NTOT_CSV)
    if have_nt:
        nt = pd.read_csv(NTOT_CSV).set_index("label")
        for df in (r, sr):
            df["N_total"] = df.label.map(nt.N_total_median)
            df["N_total_Dmin"] = df.label.map(nt.D_min_nm)
        miss = sr.label[sr.N_total.isna()].tolist()
        if miss:
            print(f"  no N_total in {NTOT_CSV} for: {', '.join(miss)} (rerun source_ntot.py)")
    else:
        print(f"  {NTOT_CSV} not found: markers not sized by N_total (run python source_ntot.py)")
        r["N_total"], r["N_total_Dmin"] = np.nan, np.nan
    os.makedirs("results", exist_ok=True)
    r.to_csv("results/s_at_ddelta.csv", index=False, float_format="%.3f")
    with pd.option_context("display.width", 200, "display.max_colwidth", 60):
        print(r[["label", "quality", "n", "D_Delta", "D_lo", "D_hi", "S_at_D", "S_lo", "S_hi", "S100", "file"]]
              .round(2).to_string(index=False))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    fig, ax = plt.subplots(figsize=(10, 7))
    for _, x in r.iterrows():
        xe = [[max(x.D_Delta - x.D_lo, 0)], [max(x.D_hi - x.D_Delta, 0)]] if np.isfinite(x.D_lo) else None
        ye = [[max(x.S_at_D - x.S_lo, 0)], [max(x.S_hi - x.S_at_D, 0)]] if np.isfinite(x.S_lo) else None
        al = QA.get(x.quality, 0.55)
        ax.errorbar(x.D_Delta, x.S_at_D, xerr=xe, yerr=ye, fmt=MK[x.method], color=REG_COL[x.regime], ms=8,
                    mec="k", mew=0.6, alpha=al, elinewidth=1, capsize=2)
        ax.annotate(x.label, (x.D_Delta, x.S_at_D), xytext=LABEL_OFF.get(x.label, (5, 4)), textcoords="offset points",
                    fontsize=7.5, alpha=max(al, 0.6), ha="right" if LABEL_OFF.get(x.label, (5, 4))[0] < 0 else "left")
    ax.axhline(0, color="0.6", lw=0.8); ax.axhline(1, color="0.6", lw=0.8, ls=":")
    ax.set(xscale="log", xlabel="closure diameter D$_\\Delta$ (nm)", ylabel="S(D$_\\Delta$) = dln N$_d$ / dln N(>D$_\\Delta$)",
           title="Susceptibility at the closure diameter vs the closure diameter (faded: not robust/moderate)")
    from matplotlib.ticker import FixedLocator, ScalarFormatter, NullFormatter
    ax.xaxis.set_major_locator(FixedLocator([20, 30, 50, 70, 100, 150, 200, 300]))
    ax.xaxis.set_major_formatter(ScalarFormatter()); ax.xaxis.set_minor_formatter(NullFormatter())
    ax.grid(alpha=0.3)
    h = ([Line2D([], [], ls="", marker="o", color=c, mec="k", ms=8, label=k) for k, c in REG_COL.items()]
         + [Line2D([], [], ls="", marker=m, color="0.7", mec="k", ms=8, label=k) for k, m in MK.items()])
    ax.legend(handles=h, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=5, frameon=False)
    fig.tight_layout()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    fig.savefig(a.out, dpi=150)
    print(f"\nSaved {a.out} and results/s_at_ddelta.csv ({len(r)} sources)")
    if have_nt:
        plot_vs_ntot(sr, os.path.join(os.path.dirname(a.out), "s_ddelta_vs_ntot.png"))


def plot_vs_ntot(sr, out):
    """S(100 nm) and D_Delta against the median total aerosol number of each source."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, ScalarFormatter, NullFormatter
    from scipy.stats import spearmanr
    sr = sr[np.isfinite(sr.N_total)].copy()
    sr["hollow"] = sr.N_total_Dmin >= HOLLOW_DMIN
    good = sr.quality.isin(["robust", "moderate"]) & ~sr.hollow
    fig, axs = plt.subplots(1, 2, figsize=(14, 6))
    for ax, y, lo, hi, lab in [(axs[0], "S100", "S100_lo", "S100_hi", "S(100 nm)"),
                               (axs[1], "D_Delta", None, None, "D$_\\Delta$ (nm)")]:
        for _, x in sr[np.isfinite(sr[y])].iterrows():
            ye = [[max(x[y] - x[lo], 0)], [max(x[hi] - x[y], 0)]] if lo and np.isfinite(x[lo]) else None
            al = QA.get(x.quality, 0.55)
            ax.errorbar(x.N_total, x[y], yerr=ye, fmt=MK[x.method], color=REG_COL[x.regime], ms=8,
                        mfc="white" if x.hollow else REG_COL[x.regime], mec="k", mew=0.6, alpha=al, elinewidth=1, capsize=2)
            if x.quality in ("robust", "moderate"):
                ax.annotate(x.label, (x.N_total, x[y]), xytext=(5, 3), textcoords="offset points", fontsize=7, alpha=max(al, 0.6))
        g = sr[good & np.isfinite(sr[y])]
        rho, p = spearmanr(np.log10(g.N_total), g[y])
        ax.set(xscale="log", xlabel="median total aerosol number N$_{tot}$ (cm$^{-3}$)", ylabel=lab)
        ax.set_title(f"{lab} vs N$_{{tot}}$\nSpearman $\\rho$ = {rho:.2f}, p = {p:.3f} (n = {len(g)}: robust/moderate, true totals)",
                     fontsize=10)
        ax.grid(alpha=0.3)
    axs[0].axhline(0, color="0.6", lw=0.8); axs[0].axhline(1, color="0.6", lw=0.8, ls=":")
    axs[1].set_yscale("log")
    axs[1].yaxis.set_major_locator(FixedLocator([20, 30, 50, 70, 100, 150, 200, 300]))
    axs[1].yaxis.set_major_formatter(ScalarFormatter()); axs[1].yaxis.set_minor_formatter(NullFormatter())
    h = ([Line2D([], [], ls="", marker="o", color=c, mec="k", ms=8, label=k) for k, c in REG_COL.items()]
         + [Line2D([], [], ls="", marker=m, color="0.7", mec="k", ms=8, label=k) for k, m in MK.items()]
         + [Line2D([], [], ls="", marker="o", mfc="white", mec="k", ms=8, label="hollow: N only above 60-95 nm")])
    fig.legend(handles=h, fontsize=8, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.09))
    fig.suptitle("Susceptibility and closure diameter against aerosol loading (fainter = lower quality; S with 95% day-block CI)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    sr.to_csv("results/s_ddelta_vs_ntot.csv", index=False, float_format="%.3f")
    print(f"Saved {out} and results/s_ddelta_vs_ntot.csv ({len(sr)} sources)")


if __name__ == "__main__":
    main()
