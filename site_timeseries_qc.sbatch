#!/bin/bash
# Site time series with gaps and questionable periods (site_timeseries_qc.py). Default Norunda; other sites:
#   sbatch --export=ALL,QC_ARGS="--build results/hyytiala/hyytiala_cloudnet_gen.nc --name hyytiala --drop-years 2014 2022 --drop-range none none" site_timeseries_qc.sbatch
#SBATCH -A naiss2026-1-3-cpu
#SBATCH -p cpu
#SBATCH -n 1
#SBATCH -c 1
#SBATCH --mem=8G
#SBATCH -t 00:40:00
#SBATCH -J site_qc
#SBATCH -o logs/site_timeseries_qc_%j.log
module purge 2>/dev/null || true
unset LD_LIBRARY_PATH PYTHONPATH
source ~/miniconda3/etc/profile.d/conda.sh
conda activate analysis || { echo "conda activate failed"; exit 1; }
python -u site_timeseries_qc.py ${QC_ARGS:-}
