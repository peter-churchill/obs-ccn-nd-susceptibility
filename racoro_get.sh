#!/bin/bash
# Download the RACORO (SGP, CIRPAS Twin Otter, 22 Jan - 30 Jun 2009, 59 flights) files needed for the
# below-cloud pairing from the public ARM IOP archive into data/aircraft/racoro/<folder>/.
#   bash racoro_get.sh --dry-run   # list what would be fetched (sizes from the listings)
#   nohup bash racoro_get.sh > logs/racoro_get.log 2>&1 &   # download in the background (resumable: -nc skips
#                                                           # files already there); per-folder wget logs in logs/
#
# Folders (https://iop.archive.arm.gov/arm-iop-file/2009/sgp/racoro/):
#   comstock-merged   1-Hz merged CDF per flight (state, position, cloud and aerosol probes; ~170 MB) + readme
#   jonsson-cas       CAS 0.5-50 um, 10 Hz text (CASF_10hz_YYYYMMDD.TXT, ~560 MB) + README_CASF.doc
#   jonsson-pcasp     PCASP 0.1-3 um, 1 Hz (PCASP_YYMMDDNN.txt, ~330 MB) + pcasp_bounds.txt, pcasp_header.txt, cal
#   jonsson-cabin     1-Hz CABIN state/position only (CABIN_1hz_*, ~500 MB) + readmes; the 10-Hz files are skipped
#   collins-dma       Texas A&M DMA/SMPS ~12-580 nm, ~1-min scans, one folder per flight day + DMA_readme.doc
#   mcfarquhar-microphysics  best-estimate 1-Hz cloud microphysics (Nd etc.) from all cloud probes
#   andrews-ccn_ss    1 Hz CCN (two-column DMT; column 2 held at 0.2 %), actual SS from an instrument model; one CSV per flight
#   woods-ccn         the raw Twin Otter CCN files (CCN_YYMMDDNN.TXT)
set -u
BASE=https://iop.archive.arm.gov/arm-iop-file/2009/sgp/racoro
OUT=data/aircraft/racoro
DRY=${1:-}

get(){   # folder, accept pattern (wget -A), [reject pattern]
  local d=$1 acc=$2 rej=${3:-}
  mkdir -p "$OUT/$d"
  if [ "$DRY" = "--dry-run" ]; then
    echo "== $d"; wget -q -O - "$BASE/$d/" | grep -oE 'href="[^"?/][^"]*"' | sed 's/href="//; s/"$//' | head -200 | tr '\n' ' '; echo
    return
  fi
  mkdir -p logs
  wget -r -np -nH --cut-dirs=4 -nc -e robots=off --tries=5 --waitretry=10 --wait=0.5 \
       -R "index.html*${rej:+,$rej}" -A "$acc" -P "$OUT" "$BASE/$d/" > "logs/racoro_wget_$d.log" 2>&1
  echo "$d: wget exit $? (0 ok, 4 network, 8 server error); errors: $(grep -cE 'ERROR|failed' logs/racoro_wget_$d.log)"
  grep -E "ERROR|failed" "logs/racoro_wget_$d.log" | sort | uniq -c | head -3
  echo "$d: $(find "$OUT/$d" -type f | wc -l) files, $(du -sh "$OUT/$d" | cut -f1)"
}

get comstock-merged          "*.cdf,*.doc,*.pdf,*.txt"
get jonsson-cas              "*.TXT,*.doc,*.txt"
get jonsson-pcasp            "*.txt,*.pdf"
get jonsson-cabin            "CABIN_1hz_*,*.doc"           "CABIN_10hz_*"
get collins-dma              "*"
get mcfarquhar-microphysics  "*"
get andrews-ccn_ss            "*.csv,*.png"
get woods-ccn                 "*.TXT,*.doc"
