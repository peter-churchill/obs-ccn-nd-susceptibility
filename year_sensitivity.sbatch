#!/bin/bash
# S(100 nm) and D_Delta for each Cloudnet year selection (year_sensitivity.py), plus the year-exclusion figures
# with N(>100 nm) and N(>50 nm).
#   sbatch year_sensitivity.sbatch            (repo root)
#SBATCH -A naiss2026-1-3-cpu
#SBATCH -p cpu
#SBATCH -n 1
#SBATCH -c 1
#SBATCH --mem=8G
#SBATCH -t 01:30:00
#SBATCH -J yr_sens
#SBATCH -o logs/year_sensitivity_%j.log
# Clean environment: no modules or library paths inherited from the submitting shell (a mixed-in HDF5 crashed
# netCDF4 at import, "free(): invalid next size"), and conda sourced explicitly (no reliance on .bashrc).
module purge 2>/dev/null || true
unset LD_LIBRARY_PATH PYTHONPATH
source ~/miniconda3/etc/profile.d/conda.sh
conda activate "${CONDA_ENV:-analysis}" || { echo "conda activate failed"; exit 1; }
python -c "import numpy, xarray, netCDF4; print('python ok:', __import__('sys').executable)" || { echo "import check failed"; exit 1; }
set -u
python -u year_sensitivity.py
python -u plot_year_exclusions.py
python -u plot_year_exclusions.py --dcut 50
