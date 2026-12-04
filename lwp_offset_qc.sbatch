#!/bin/bash
# LWP-offset screen for every Cloudnet source (lwp_offset_qc.py --stage qc). Download the lwc files first, on the
# login node:  python lwp_offset_qc.py --stage download
#   sbatch lwp_offset_qc.sbatch                         (repo root; log logs/lwp_offset_qc_<jobid>.log)
#   sbatch --export=ALL,QC_ARGS="--sites norunda hyytiala" lwp_offset_qc.sbatch
#SBATCH -A naiss2026-1-3-cpu
#SBATCH -p cpu
#SBATCH -n 1
#SBATCH -c 1
#SBATCH --mem=8G
#SBATCH -t 04:00:00
#SBATCH -J lwp_qc
#SBATCH -o logs/lwp_offset_qc_%j.log
module purge 2>/dev/null || true
unset LD_LIBRARY_PATH PYTHONPATH
source ~/miniconda3/etc/profile.d/conda.sh
conda activate analysis || { echo "conda activate failed"; exit 1; }
python -u lwp_offset_qc.py --stage qc ${QC_ARGS:-}
