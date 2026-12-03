#!/bin/bash -l
# Rebuild the median-built aircraft files the synthesis uses (ACE-ENA, ACTIVATE + seasonal split, NAAMES, CAMP2Ex, ORACLES)
# with the mean below-cloud size distribution, from each file's recorded options. Old files kept as *_aermedian.nc.
#   sbatch rebuild_aircraft_mean.sbatch            (repo root)
#SBATCH -A naiss2026-1-3-cpu
#SBATCH -p cpu
#SBATCH -n 1
#SBATCH -c 2
#SBATCH --mem=16G
#SBATCH -t 03:00:00
#SBATCH -J acft_mean
#SBATCH -o logs/rebuild_aircraft_mean_%j.log
conda activate "${CONDA_ENV:-analysis}" || { echo "conda activate failed"; exit 1; }
python -c "import numpy, xarray, netCDF4" || { echo "wrong python: $(which python)"; exit 1; }
set -u
python -u rebuild_aircraft_mean.py --synthesis
python -u aircraft_psd_check.py | grep -E "campaign|ace-ena|activate|naames|camp2ex|oracles"
