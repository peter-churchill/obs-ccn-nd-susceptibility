#!/bin/bash
# Cloudnet der generated from categorize where the portal has none, then rebuild with portal + generated der.
# Downloads first on the login node:  python cloudnet_gen_der.py --sites <sites> --stage download
#   sbatch --export=ALL,SITES="arm-bankhead arm-andoya hyytiala kenttarova" cloudnet_gen_der.sbatch   (repo root)
#SBATCH -A naiss2026-1-3-cpu
#SBATCH -p cpu
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 06:00:00
#SBATCH -J cn_gen
#SBATCH -o logs/cloudnet_gen_der_%j.log
set -u
source ~/miniconda3/etc/profile.d/conda.sh
conda activate analysis
SITES=${SITES:-"arm-bankhead arm-andoya hyytiala kenttarova"}
python -u cloudnet_gen_der.py --sites $SITES --stage build --jobs 8
