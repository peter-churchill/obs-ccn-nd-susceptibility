#!/bin/bash -l
# Rebuild every synthesis aircraft campaign with tighter co-location (20 km, +-15 min) as *_coloc.nc + quicklook.
#   sbatch aircraft_colocate.sbatch                       (repo root)
#   sbatch --export=ALL,COLOC_ARGS="--max-dist 10 --max-dt 600 --tag coloc10" aircraft_colocate.sbatch
#SBATCH -A naiss2026-1-3-cpu
#SBATCH -p cpu
#SBATCH -n 1
#SBATCH -c 1
#SBATCH --mem=8G
#SBATCH -t 03:00:00
#SBATCH -J acft_coloc
#SBATCH -o logs/aircraft_colocate_%j.log
conda activate "${CONDA_ENV:-analysis}" || { echo "conda activate failed"; exit 1; }
python -c "import numpy, xarray, netCDF4" || { echo "wrong python: $(which python)"; exit 1; }
set -u
python -u aircraft_colocate.py ${COLOC_ARGS:-}
