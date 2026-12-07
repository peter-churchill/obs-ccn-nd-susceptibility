#!/bin/bash
# Build Cloudnet sites paired with an EBAS size distribution (cloudnet_ebas_add.py --stage build) and run their quicklooks.
# Download first on the login node, with the same SITES/PICK:
#   python cloudnet_ebas_add.py --sites lindenberg munich juelich --pick lindenberg=DE0044R munich=DE0043G juelich=BE0007R --stage download
#   sbatch new_ebas_sites.sbatch                                   (repo root; defaults below)
#   sbatch --export=ALL,SITES="juelich",PICK="juelich=DE0069B" new_ebas_sites.sbatch
#SBATCH -A naiss2026-1-3-cpu
#SBATCH -p cpu
#SBATCH -n 1
#SBATCH -c 1
#SBATCH --mem=16G
#SBATCH -t 04:00:00
#SBATCH -J ebas_new
#SBATCH -o logs/new_ebas_sites_%j.log
module purge 2>/dev/null || true
unset LD_LIBRARY_PATH PYTHONPATH
source ~/miniconda3/etc/profile.d/conda.sh
conda activate analysis || { echo "conda activate failed"; exit 1; }
SITES=${SITES:-"lindenberg munich juelich"}
PICK=${PICK:-"lindenberg=DE0044R munich=DE0043G juelich=BE0007R"}
python -u cloudnet_ebas_add.py --sites $SITES --pick $PICK --stage build
for s in $SITES; do
  for f in results/$s/*_quicklook.txt; do [ -f "$f" ] && { echo "== $f"; grep -E "^Using|^S\(100|^D_Delta" "$f"; }; done
done
