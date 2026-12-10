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
| ACAPEX, GoAmazon (G-1) | no inlet state in merged files (GoAmazon inletcvi download blocked) |
| CACTI (G-1) | inlet state present; raw FIMS (coraaffimsF1.b1) not downloaded |
| ACTIVATE, CAMP2Ex (NASA) | InletFlag_LARGE present; EF location unknown; not tried |
| VOCALS-REx | CVI total count only (no size distribution) |

## Open issues
- ARM Live rejects the token for user pchurchill (fresh token too); support email drafted. Data Discovery orders + wget still work.
- Ground CVIs (e.g. Zeppelin GCVI, AO2018 GCVI) are a different setup: zeppelin_gcvi_build.py, ao2018_cvi_build.py.
