#!/bin/bash
# ACTIVATE in-cloud CVI pairing (aircraft_cvi.ActivateCVIPairing): residual-only and total (residual + interstitial),
# each followed by the quicklook.   sbatch activate_cvi.sbatch   (repo root)
# Needs a compute node: all 174 flights at 1 Hz (LAS, FCDP, met) were killed for memory on the login node.
# Log: logs/activate_cvi_<jobid>.log
#SBATCH -A naiss2026-1-3-cpu
#SBATCH -p cpu
#SBATCH -n 1
#SBATCH -c 2
#SBATCH --mem=48G
#SBATCH -t 01:30:00
#SBATCH -J act_cvi
#SBATCH -o logs/activate_cvi_%j.log
module purge 2>/dev/null || true
unset LD_LIBRARY_PATH PYTHONPATH
source ~/miniconda3/etc/profile.d/conda.sh
conda activate analysis || { echo "conda activate failed"; exit 1; }
set -u
A="--format activate --cloud-dir data/aircraft/activate/cloud --aerosol-dir data/aircraft/activate/aerosol --aerosol-pairing cvi"
for comp in residual total; do
    out=results/aircraft/activate_aircraft_cvi_${comp}.nc
    echo "=== ${comp}  $(date +%H:%M)"
    python -u aircraft_build.py $A --cvi-component $comp --site-name "ACTIVATE (HU-25 Falcon), CVI ${comp}" --out $out \
        || { echo "   build FAILED"; continue; }
    python -u arm_ena_nd_pnsd.py quicklook $out --min-cloud-frac 0.5
done
echo "=== done  $(date +%H:%M)"
