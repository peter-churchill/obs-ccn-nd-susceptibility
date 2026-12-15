#!/bin/bash
# Download the harmonized CIRPAS Twin Otter marine stratocumulus data set (Sorooshian et al. 2018, Sci. Data 5,
# 180026; figshare doi:10.6084/m9.figshare.5099983, version 11): one zip of 1-Hz CSV files per campaign, all off
# California in summer, same core instruments (CAS/CDP/FSSP droplets, PCASP 0.1-2.6 um, SMPS ~10-800 nm, position).
#   bash cirpas_get.sh            # download (~420 MB) and unzip into data/aircraft/cirpas/<campaign>/
# Campaigns: MASE1 (2005), MASE2 (2007), E-PEACE (2011), NICE (2013), BOAS (2015), FASE (2016), MACAWS (2018),
# MONARC (2019), CSM; ReadMe_V5.docx describes columns and units for all.
set -u
OUT=data/aircraft/cirpas
mkdir -p "$OUT/zip" logs
get(){ [ -s "$OUT/zip/$2" ] && { echo "$2 already there"; return; }
       wget -q --tries=5 --waitretry=10 -O "$OUT/zip/$2" "https://ndownloader.figshare.com/files/$1" \
         && echo "$2 $(du -h "$OUT/zip/$2" | cut -f1)" || echo "$2 FAILED"; }
get 30711893 ReadMe_V5.docx
get 30712679 PlottingCode_V5.m
get 30711896 Map_California.csv
for p in 30711917:MASE1 30711929:MASE2 30711905:E-PEACE 30711956:NICE 30711902:BOAS 30711911:FASE \
         30711914:MACAWS 30711947:MONARC 30712682:CSM; do
  get "${p%%:*}" "${p#*:}.zip"
done
for z in "$OUT"/zip/*.zip; do
  c=$(basename "$z" .zip); mkdir -p "$OUT/$c"
  unzip -oq "$z" -d "$OUT/$c" && echo "$c: $(find "$OUT/$c" -type f | wc -l) files" || echo "$c: unzip FAILED"
done
cp -f "$OUT/zip/ReadMe_V5.docx" "$OUT/" 2>/dev/null
