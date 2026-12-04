#!/bin/bash
# Execute aircraft_overview.ipynb in place (figures -> figures/aircraft/).   sbatch aircraft_nb.sbatch   (repo root)
# Log: logs/aircraft_nb_<jobid>.log; the notebook's own output in logs/nb_aircraft_overview.log.
#SBATCH -A naiss2026-1-3-cpu
#SBATCH -p cpu
#SBATCH -n 1
#SBATCH -c 1
#SBATCH --mem=12G
#SBATCH -t 00:40:00
#SBATCH -J acft_nb
#SBATCH -o logs/aircraft_nb_%j.log
module purge 2>/dev/null || true
unset LD_LIBRARY_PATH PYTHONPATH
source ~/miniconda3/etc/profile.d/conda.sh
conda activate analysis || { echo "conda activate failed"; exit 1; }
set -u
echo "=== aircraft_overview  $(date +%H:%M)"
if jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 aircraft_overview.ipynb \
        > logs/nb_aircraft_overview.log 2>&1; then
    echo "   ok"
else
    echo "   FAILED - last lines of logs/nb_aircraft_overview.log:"; tail -15 logs/nb_aircraft_overview.log
fi
grep -a "droplet spectrum: dropped" aircraft_overview.ipynb | sed 's/\\n.*//; s/^ *"//' | head
echo "=== done  $(date +%H:%M)"
