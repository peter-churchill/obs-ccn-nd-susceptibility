# In-cloud CVI pairing (Virtanen-style): what we know so far

Written 2026-12-10 as a starting point for adding ARM CVI sites and campaigns to the in-situ susceptibility dataset.

## Method
Virtanen et al. (2025) pair in-cloud Nd with the aerosol of the same air: the total inlet (droplet residuals plus
interstitial). With a CVI and an isokinetic (interstitial) inlet, per cloud pass (aircraft) or in-cloud hour (ground):

    residual     = size distribution behind the CVI / enhancement factor (EF)
    interstitial = size distribution on the isokinetic inlet, in cloud
    total        = residual + interstitial    -> N(>D) -> S(D), D_Delta

## Requirements a dataset must meet (all learned the hard way)
1. Inlet state each second/scan: which inlet the sizer sampled (G-1: inletcvi inlet_selector / cvi_mode;
   NCAR: CVINLET, CVIFLAG; NASA LARGE: InletFlag_LARGE; Petters EPCAPE: cvi_flag per scan).
   ACAPEX and GoAmazon merged files lack it (inlet_selector empty / missing).
2. A size distribution behind the switched inlet (G-1: raw FIMS b1; the merged aerosolsd blanks FIMS while on CVI).
3. The EF, per second, or residuals already corrected. Check with closure: residual number / droplets above the cut
   should be ~1-1.5 (ACE-ENA FIMS 1.55, CPC/EF 0.96; SOCRATES 1.5). EPCAPE Mt Soledad (Petters SMPS): ~10 -> not EF-corrected,
   EF not in the files.
4. A CVI cut small enough to catch most droplets: droplets above cut / CDNC (ACE-ENA 0.89, SOCRATES 0.98; HI-SCALE 0.29 -> unusable).
5. Enough in-cloud isokinetic time for the interstitial (HI-SCALE 3 passes, Mt Soledad 3-4 hours -> unusable).
6. An interstitial that is real: interstitial N(>150-200 nm) must fall with size; in-cloud total should be ~1x the below-cloud
   aerosol on the same passes (ACE-ENA 0.82). Wing probes (SOCRATES wing UHSAS) count droplet fragments: 2.5-7x, unusable.
7. Residuals alone give no D_Delta (one residual per droplet by construction); S only above the activation diameter.

## Checks to run for every new dataset
- Sizer on the switched inlet? If no inlet flag, test at valve switches: a sizer behind the CVI must jump with the CVI-side CPC; one on the isokinetic inlet stays ~1 (CACTI UHSAS: 0.96/1.04).
- Units: raw FIMS b1 is dN/dlogDp despite "Number concentration" (reading it per bin inflated ~17x).
- Empty edge bins (FIMS ~600 nm top bin) make N(>D) undefined; drop bins finite in < 90% of in-cloud seconds.
- Same-pass test: does closer / in-cloud pairing change S, or only which passes are kept?
  (ACE-ENA: S unchanged on the same passes; D_Delta ~20 nm lower in cloud. CACTI below-cloud co-location: half subset, half pairing.)

## Code (repo obs-ccn-nd-susceptibility)
- aircraft_cvi.py: CVIPairing (ARM G-1: raw FIMS + inletcvi / merged inletcvi_*), NCARCVIPairing (RAF LRT: CUHSAS_CVIU / CVCFACT,
  wing UHSAS); used by aircraft_build.py --aerosol-pairing cvi [--cvi-component total|residual|interstitial].
- epcape_cvi_build.py: ground version for EPCAPE Mt Soledad (Petters SMPS epc10denudedccnS2.b1 + FM-120), --ef, --component.
- cvi_review.py: closure scatter + residual/interstitial spectra page.  cvi_inventory.py: CVI variables per aircraft campaign.

## Results
| dataset | status |
|---|---|
| ACE-ENA (G-1) | works: 152 passes, S(100) 0.72, D_Delta 112 nm; same passes below cloud S ~0.65, D_Delta 135 |
| SOCRATES (GV) | residuals fine, wing UHSAS interstitial unusable |
| HI-SCALE (G-1) | CVI cut misses ~70% of droplets; ~no in-cloud isokinetic time; FIMS units unclear |
| EPCAPE Mt Soledad | Petters residual / FM-120 N9 (198 h, Mar-Jul 2023): median 10.4, IQR 6.7-15, monthly medians 8.1 (Mar-Apr), 9.4, 14.1, 11.6 (Jul). With EF 6.7 -> ~1.55 (= ACE-ENA FIMS) but scatter x2 and drift. The CVI was ECCC's (Liggio/Wheeler) year-long Brechtel GCVI, shared (FM-120 mounted behind it); flows/EF log should be with ECCC. Residuals not EF-corrected, EF not in files; few in-cloud isokinetic scans; email to Petters/Russell drafted |
| EPCAPE Petters order 105138 (3.7 GB) | epc10denudedccnS2.b1 + raw rack files = the dataset above; not needed again |
| ACAPEX, GoAmazon (G-1) | no inlet state in merged files (GoAmazon inletcvi download blocked) |
| CACTI (G-1) | OUT (2026-12-10): no FIMS for CACTI (merged BEASD uses SMPS). Merged aerosolsd on CVI seconds is ambient, not residuals (N ~28x raw CVI CPC). IOP archive 2018/cor/cacti: pekour-opccvi = Climet OPC behind CVI but 0.72-11.4 um only (super-micron residuals); mei-smps (64 s scans) and tomlinson-uhsas have no inlet flag, and at the 18 valve switches on 20181112 UHSAS after/before = 0.96 / 1.04 (CPC_cvi -> 0 on CVI->ISO), SMPS/CPC_iso ratio same in CVI and ISO scans -> both stayed on the isokinetic inlet. Residuals = CPC count + coarse OPC only -> no S(D) |
| ACTIVATE (NASA HU-25, 2020-22) | BUILT (aircraft_cvi.ActivateCVIPairing, activate_cvi.sbatch; job 6454890, 3.5 min, MaxRSS 1.0 GB). LAS on the switched line (proven: CVI in clear air 14 vs 369 cm-3); 43275 in-cloud residual s, 2728 interstitial s, 174 flights. RESIDUAL only: 746 passes / 73 flights, residual / all FCDP droplets 1.21 (IQR 0.77-1.76), Spearman 0.20; S(100) 0.18 [-0.03, 0.38], D_Delta 128 [114, 145] nm. TOTAL: 22 passes / 9 flights, residual/total 0.43 (interstitial >100 nm too large, req. 6), S(100) 0.03 [-2.7, 0.6]. Compare below-cloud ACTIVATE: winter S 1.13 / D_Delta 80, summer 0.64 / 103 -> CVI S much lower: residual counts scatter (no EF distributed, Spearman 0.2) so the slope is diluted toward 0; residual-only also misses the interstitial. Not usable as S until LARGE (Ziemba/Moore/Shook) give the CVI EF and cut |
| CAMP2Ex (NASA) | InletFlag_LARGE present; not tried |
| VOCALS-REx | CVI total count only (no size distribution) |
| TCAP (G-1, Feb 2013) | OUT (2026-12-10): data/aircraft/tcap (pekour-cvi E_f/C_50, uhsas 10 s, cpc, cdp, iwg1). CPC 3010 A = isokinetic, B = CVI. tcap_inlet_check.py over 12 flights: at CVI on/off transitions UHSAS after/before 1.14 / 0.97 vs CPC_A 1.08 / 0.91 and CPC_B 170 / 0.00 -> UHSAS on the isokinetic inlet; pooled CVI-on UHSAS/CPC_B 14.6 (not ~1), r(logU,logB) -0.17. Residuals = CPC_B count only -> no S(D) |
| CHAPS (G-1, June 2007) | CHECKED: Instrument Guide puts FIMS (35-110 nm), TSEMS/DMA (16-444 nm) and PCASP on the isokinetic inlet only; CVI line = CPC 3010, PSAP, neph, TDL, TRAC. Ogren files have per-second EF (EF_dil_flag), inlet_for_cvi_inst.txt, CVI flag in flags field, EF-corrected. -> CVI total count only (residual-number closure possible, no S(D)); below-cloud pairing instead: chaps_build.py, by flight-guide leg (no position in public files), 62 passes / 4 flights, S(100) 0.58 [0.32, 2.62], D_Delta 163 nm (DMA); PCASP 0.67, 152 nm -> in synthesis as low |
| MASRAD (AMF Pt Reyes, July 2005) | IOP archive 2005/pye/masrad-ccnc: laskin-smps_cvi (Pt_Reyes_SMPS_CVI_line.xls) + berkowitz-ams. Campaign page: parallel interstitial inlet (5 um cut) with its own SMPS, but masrad-subm_aerosol/wang-smps is EMPTY -> interstitial SMPS not archived there; EF unknown. Ask Laskin/Wang |
| EPCAPE LANL (Mt Soledad GCVI, 20 Oct - 4 Dec 2023) | OUT (2026-12-10, epcape_lanl_check.py / epcape_lanl_diag.py). Time base OK (CVI-on vs FM-120 cloud peaks at lag 0) but only 31% of CVI-on s are in FM-120 cloud. SMPS 15-495 nm usable (top bins missing in ~20% of scans). Residual closure on 45 in-cloud SMPS scans: raw N_res/N9 = 1.21 (IQR 0.99-2.62) -> with the stated EF 6.7 only 0.18: either already corrected or the SMPS undercounts. CPC on the CVI: 2/3 of rows NaN; the valid CVI rows are all at FM-120 LWC < 0.05 -> no CPC closure. LANL SMPS vs SEMS in clear air (FM-120 LWC < 0.01): 0.6x, r(log) only 0.27 even on hourly means -> one of the two sizers is suspect. Clear-air pairing: 11 cloudy hours in the window, 5 matched -> too few. Does not settle the Petters EF |
| SAIL | ARM CVI listing is a satellite product only; no in-situ CVI -> dropped |

## Residual count instead of residual sizes? (ace_ena_count_vs_sized.py, 2026-12-11)
Tested on ACE-ENA (142 common passes): total = interstitial(>D) + residual COUNT, vs the sized total.
- Residuals are not all large: share of residual number below D = 0.32 (50 nm), 0.52 (100 nm), 0.74 (150 nm), medians.
- S(100): sized 0.67 [0.17, 0.94]; count FIMS 0.20; count CVI CPC/EF 0.32; FCDP droplets above cut 1.13 (Nd on both axes).
- D_Delta: sized 109 [90, 126] nm; count versions 214-217 nm or no crossing.
- -> a count cannot stand in for the residual spectrum at any D >= 50 nm: CHAPS / TCAP / CACTI stay below-cloud pairing only.
- Open: 32% of FIMS residuals below 50 nm is more than activation would give; small-particle carry-over or droplet breakup in
  the CVI (Pekour & Cziczo) would bias the sized total too.

## Open issues
- ARM Live rejects the token for user pchurchill (fresh token too); support email drafted. Data Discovery orders + wget still work.
- ISDAC (2008, NSA, non-G-1 aircraft, mixed-phase): parked 2026-12-10, come back to it. Ice residuals threaten requirements 4 and 6.
- Two off-site ARM CVI campaigns still unidentified.
- Ground CVIs (e.g. Zeppelin GCVI, AO2018 GCVI) are a different setup: zeppelin_gcvi_build.py, ao2018_cvi_build.py.
