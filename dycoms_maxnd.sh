#!/bin/bash
# DYCOMS-II rebuild with 1-Hz FSSP glitches removed (--max-nd 3000 cm-3), next to the current build for comparison.
# Folders and site name are taken from the current build. Run from the repo root (small: OK on the login node):
#   bash dycoms_maxnd.sh
set -e
src=results/aircraft/dycoms-ii_aircraft_pcasp.nc
out=results/aircraft/dycoms-ii_aircraft_pcasp_maxnd.nc
eval "$(python - "$src" <<'EOF'
import shlex, sys
import xarray as xr
a = xr.open_dataset(sys.argv[1]).attrs
for k in ("cloud_dir", "aerosol_dir", "site"):
    print(f"{k}={shlex.quote(str(a.get(k, '')))}")
print("settings=" + shlex.quote(str(a.get("settings", ""))))
EOF
)"
echo "cloud_dir=$cloud_dir  aerosol_dir=$aerosol_dir"
echo "current build settings: $settings"
python -u aircraft_build.py --format ncar --ncar-cloud-probe fssp --ncar-aerosol-probe pcasp \
    --cloud-dir "$cloud_dir" --aerosol-dir "$aerosol_dir" --site-name "$site" --max-nd 3000 --out $out
python -u arm_ena_nd_pnsd.py quicklook $out --min-cloud-frac 0.5 > ${out%.nc}_quicklook.txt 2>&1
grep -E "^Using|^S\(100|^D_Delta" ${out%.nc}_quicklook.txt
python - "$src" "$out" <<'EOF'
import sys
import numpy as np, pandas as pd, xarray as xr
for f in sys.argv[1:]:
    with xr.open_dataset(f) as ds:
        y = ds.CDNC.values; d = pd.DatetimeIndex(ds.time.values).normalize()
    s = pd.Series(y, index=d)
    print(f"\n{f.split('/')[-1]}: {len(y)} passes, median Nd {np.nanmedian(y):.0f}, max {np.nanmax(y):.0f}, "
          f"passes > 1000: {(y > 1000).sum()}")
    g = s.groupby(level=0)
    print(pd.DataFrame({"passes": g.size(), "Nd_median": g.median().round(0), "Nd_max": g.max().round(0)}).to_string())
EOF
