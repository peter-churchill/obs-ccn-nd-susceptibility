#!/bin/bash
#SBATCH -A naiss2026-1-3-cpu -p cpu -n 1 --mem=4G -t 01:30:00 -J ac_follow -o logs/aircraft_followups_%j.log
# Follow-up builds for the aircraft synthesis (2026-12-17):
#   1. CAESAR liquid-only test: in-cloud seconds at or above -5 C and 0 C (Nd > N_total in 29 % of passes: ice?)
#   2. --min-aer 200: every pass averages >= 200 s of below-cloud aerosol (2-3 SMPS/DMA scans) for the scanning sizers
#   3. NiCE: LWC from the CASF bins (no PVM in its Cabin file)
#   4. review pages for every campaign and the comparison figure
# Outputs sit beside the current builds (new file names), so nothing in the synthesis changes until SOURCES does.
export PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1
B="python aircraft_build.py --met-dir none"
Q() { python arm_ena_nd_pnsd.py quicklook "$1" --min-cloud-frac 0.5 2>&1 | grep -E "passes|S\(100|D_Delta"; }

echo "######## 1. CAESAR liquid-only (UHSAS, relaxed windows)"
for t in -5 0; do
  $B --format ncar --cloud-dir data/aircraft/caesar/lrt_rf --aerosol-dir data/aircraft/caesar/lrt_rf --ncar-aerosol-probe uhsas \
     --seg-min 5 --max-above-base 500 --min-cloud-temp $t --site-name "CAESAR (UHSAS, relaxed, T >= $t C)" \
     --out results/aircraft/caesar_aircraft_relaxed_tmin${t#-}.nc 2>&1 | grep -E "min-cloud-temp|Paired|Error"
  Q results/aircraft/caesar_aircraft_relaxed_tmin${t#-}.nc
done

echo "######## 2. --min-aer 200 (scanning sizers)"
for c in MASE1 E-PEACE BOAS; do
  s=$(echo $c | tr 'A-Z' 'a-z'); echo "== $c"
  $B --format cirpas --cloud-dir data/aircraft/cirpas/$c --aerosol-dir data/aircraft/cirpas/$c --clear-nd 10 --min-aer 200 \
     --site-name "$c (CIRPAS, min-aer 200)" --out results/aircraft/cirpas_${s}_clr10_min200.nc 2>&1 | grep -E "Paired|Error"
  Q results/aircraft/cirpas_${s}_clr10_min200.nc
done
echo "== RACORO (DMA)"
$B --format racoro --racoro-aerosol dma --cloud-dir data/aircraft/racoro/jonsson-cas --aerosol-dir data/aircraft/racoro/collins-dma \
   --clear-nd 10 --min-aer 200 --site-name "RACORO (DMA, min-aer 200)" --out results/aircraft/racoro_aircraft_min200.nc 2>&1 | grep -E "Paired|Error"
Q results/aircraft/racoro_aircraft_min200.nc

echo "######## 3. NiCE (LWC from CASF bins)"
$B --format cirpas --cloud-dir data/aircraft/cirpas/NICE --aerosol-dir data/aircraft/cirpas/NICE --clear-nd 10 \
   --site-name "NiCE (CIRPAS Twin Otter)" --out results/aircraft/cirpas_nice_clr10.nc 2>&1 | grep -E "Cloud probe:|LWC|fill template|floor step|CPC|Paired|Error"
Q results/aircraft/cirpas_nice_clr10.nc

echo "######## 4. review pages and comparison figure"
python plot_s_at_ddelta.py > /dev/null
python aircraft_review.py 2>&1 | grep -vi warning | grep -E "^[A-Z]|fewer|Saved|Error"
python plot_aircraft_comparison.py 2>&1 | tail -1
