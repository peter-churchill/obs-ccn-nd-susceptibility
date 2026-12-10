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
| EPCAPE Mt Soledad | residuals not EF-corrected, EF not in files; few in-cloud isokinetic scans; email to Petters/Russell drafted |
| EPCAPE Petters order 105138 (3.7 GB) | epc10denudedccnS2.b1 + raw rack files = the dataset above; not needed again |
| ACAPEX, GoAmazon (G-1) | no inlet state in merged files (GoAmazon inletcvi download blocked) |
| CACTI (G-1) | OUT (2026-12-10): no FIMS for CACTI (merged BEASD uses SMPS). Merged aerosolsd on CVI seconds is ambient, not residuals (N ~28x raw CVI CPC). IOP archive 2018/cor/cacti: pekour-opccvi = Climet OPC behind CVI but 0.72-11.4 um only (super-micron residuals); mei-smps (64 s scans) and tomlinson-uhsas have no inlet flag, and at the 18 valve switches on 20181112 UHSAS after/before = 0.96 / 1.04 (CPC_cvi -> 0 on CVI->ISO), SMPS/CPC_iso ratio same in CVI and ISO scans -> both stayed on the isokinetic inlet. Residuals = CPC count + coarse OPC only -> no S(D) |
| ACTIVATE, CAMP2Ex (NASA) | InletFlag_LARGE present; EF location unknown; not tried |
| VOCALS-REx | CVI total count only (no size distribution) |
| TCAP (G-1, Feb 2013) | order 105142 on Arrhenius data/aircraft/tcap/pekour-cvi: 12 flights, 1 s C_50 (~11.5 um) + E_f (per second) + QC flags (roll/pitch/TAS). No inlet-state flag and no sizer in this order -> need the G-1 sizer files (SMPS/UHSAS/PCASP?) and to infer CVI periods from E_f validity |
| CHAPS (G-1, June 2007) | CHECKED: Instrument Guide puts FIMS (35-110 nm), TSEMS/DMA (16-444 nm) and PCASP on the isokinetic inlet only; CVI line = CPC 3010, PSAP, neph, TDL, TRAC. Ogren files have per-second EF (EF_dil_flag), inlet_for_cvi_inst.txt, CVI flag in flags field, EF-corrected. -> CVI total count only (residual-number closure possible, no S(D)) |
| MASRAD (AMF Pt Reyes, July 2005) | IOP archive 2005/pye/masrad-ccnc: laskin-smps_cvi (Pt_Reyes_SMPS_CVI_line.xls) + berkowitz-ams. Campaign page: parallel interstitial inlet (5 um cut) with its own SMPS, but masrad-subm_aerosol/wang-smps is EMPTY -> interstitial SMPS not archived there; EF unknown. Ask Laskin/Wang |
| EPCAPE LANL (Mt Soledad GCVI, 20 Oct - 4 Dec 2023) | all files on Arrhenius data/epcape_lanl (GCVI, SMPS, NanoScan, CPC, CCNc; orders 105143-105147). Off-CVI = main inlet, 1 um cyclone. EF 6.7 nominal, apparently not applied. RESULT: SMPS (10 min, 15-667 nm) has 80 CVI-on scans (6-7 Nov) but 0 CVI-off scans in fog (vis<1000 m) and none within 1 h of a residual scan; 52 scans mixed. NanoScan: 1 CVI-on scan. Campaign-wide 10 s GCVI has ~15 h CVI-off with vis<1000 m, but not where a sizer ran -> same failure as Petters (req. 5): residual-only, S above Dact at most. CVI-on vis p10/p50/p90 = 54/632/4407 m -> filter residual scans on visibility too. 10 s CPC (CVI_Flag) usable for residual-number closure |
| SAIL | ARM CVI listing is a satellite product only; no in-situ CVI -> dropped |

## Open issues
- ARM Live rejects the token for user pchurchill (fresh token too); support email drafted. Data Discovery orders + wget still work.
- ISDAC (2008, NSA, non-G-1 aircraft, mixed-phase): parked 2026-12-10, come back to it. Ice residuals threaten requirements 4 and 6.
- Two off-site ARM CVI campaigns still unidentified.
- Ground CVIs (e.g. Zeppelin GCVI, AO2018 GCVI) are a different setup: zeppelin_gcvi_build.py, ao2018_cvi_build.py.
