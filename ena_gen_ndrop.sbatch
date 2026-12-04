#!/bin/bash
# ARM ENA: Cloudnet der generated from categorize (data/cloudnet/arm-graciosa/der_generated) built with the ENA SMPS and
# with the ENA UHSAS, then NDROP + Cloudnet calibration and combined series (nd_combine.py).
#   sbatch ena_gen_ndrop.sbatch            (repo root)
#SBATCH -A naiss2026-1-3-cpu
#SBATCH -p cpu
#SBATCH -n 1
#SBATCH -c 1
#SBATCH --mem=16G
#SBATCH -t 03:00:00
#SBATCH -J ena_gen_nd
#SBATCH -o logs/ena_gen_ndrop_%j.log
conda activate "${CONDA_ENV:-analysis}" || { echo "conda activate failed"; exit 1; }
python -c "import numpy, xarray, netCDF4" || { echo "wrong python: $(which python)"; exit 1; }
set -u
D=data/cloudnet/arm-graciosa/der_generated
echo "generated der: $(ls $D | wc -l) files, $(ls $D | head -1) ... $(ls $D | tail -1)"
for P in smps uhsas; do
    python -u cloudnet_build.py --der-dir $D --psd data/arm/ena/$P \
        --site-name "ARM ENA (Cloudnet generated der + $P)" --out results/ena/ena_cloudnet_gen_$P.nc
done
python -u nd_combine.py --pairs ENA --n-boot 300
