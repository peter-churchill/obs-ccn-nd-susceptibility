#!/usr/bin/env python
"""Make Cloudnet der ourselves where the portal has categorize but no der, on days that have a size distribution,
and rebuild the site with portal + generated der (the candidates come from cloudnet_gen_candidates.py).

    python cloudnet_gen_der.py --sites arm-bankhead arm-andoya hyytiala kenttarova --stage plan      # login node
    python cloudnet_gen_der.py --sites arm-bankhead arm-andoya hyytiala kenttarova --stage download  # login node
    sbatch --export=ALL,SITES="arm-bankhead arm-andoya hyytiala kenttarova" cloudnet_gen_der.sbatch  # build
    python cloudnet_gen_der.py --sites vehmasmaki mace-head --stage inspect   # EBAS inlet metadata (whole air or not)

Stages
  plan      per site: portal der days, categorize days without der, how many of those have the size distribution,
            and the categorize download size
  download  categorize for those days -> data/cloudnet/<site>/categorize_gen/; portal der for every day the size
            distribution covers -> data/cloudnet/<site>/der/; lwc for all of those days -> data/cloudnet/<site>/lwc/; and (EBAS sites) the level-2 size-distribution files overlapping any Cloudnet
            day -> data/ebas/<site>/. Existing files are skipped, so it can be re-run.
  build     (offline, from results/cloudnet_gen/<site>_plan.json written by download)
            cloudnet_make_der.py -> data/cloudnet/<site>/der_generated/; one folder of links
            data/cloudnet/<site>/der_all/ (portal der where it exists, generated der otherwise); cloudnet_build.py on
            all days; quicklook with the usual Cloudnet screens. Output is a NEW file <results>/<name>_gen.nc, so the
            current build stays until we decide to swap it in. The summary prints the current and the new numbers.
  inspect   inlet/sampling attributes of one EBAS file per site (OPeNDAP), to check e.g. whether the Puijo DMPS
            samples whole air or interstitial aerosol.
The size distribution for each site is in SPEC below (ARM folder or EBAS station:instrument); --pick site=ST:instr
overrides an EBAS choice. EBAS sites use the EBAS record for all days (old and new), so if the current build used
another copy of the same instrument the S can shift a little for that reason alone.
"""
import argparse
import glob
import json
import os
import re
import subprocess
import sys
import time
import urllib.request

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cloudnet_download import file_list  # noqa: E402

THREDDS = "https://thredds.nilu.no/thredds/fileServer/ebas/"
DODS = "https://thredds.nilu.no/thredds/dodsC/ebas/"
QL = ["--min-cloud-frac", "0.5", "--max-cloud-base", "2000", "--max-cloud-top", "3000"]
DAY = re.compile(r"\.(\d{8})\.\d{6}\.")

# site: (psd kind, ARM folder or EBAS station:instrument, results folder, output stem, site name)
SPEC = {
    "arm-bankhead": ("arm", "data/arm/bnf/smps", "results/bankhead", "bankhead_cloudnet_smps", "ARM Bankhead BNF"),
    "arm-andoya": ("arm", "data/arm/anx/uhsas", "results/andoya", "andoya_cloudnet_uhsas", "ARM Andoya COMBLE"),
    "arm-graciosa": ("arm", "data/arm/ena/uhsas", "results/ena", "ena_cloudnet_uhsas", "ARM ENA"),
    "hyytiala": ("ebas", "FI0050R:dmps", "results/hyytiala", "hyytiala_cloudnet", "Hyytiala"),
    "kenttarova": ("ebas", "FI0096G:dmps", "results/kenttarova", "kenttarova_cloudnet", "Kenttarova"),
    "vehmasmaki": ("ebas", "FI0063R:dmps", "results/vehmasmaki", "vehmasmaki_cloudnet", "Kuopio Vehmasmaki"),
    "mace-head": ("ebas", "IE0031R:smps", "results/mace-head", "mace-head_cloudnet", "Mace Head"),
    "cabauw": ("ebas", "NL0011R:smps", "results/cabauw", "cabauw_cloudnet", "Cabauw"),
    "chilbolton": ("ebas", "GB0036R:smps", "results/chilbolton", "chilbolton_cloudnet", "Chilbolton (EBAS GB0036R SMPS, 49 km)"),
    "sodankyla": ("ebas", "FI0023R:dmps", "results/sodankyla", "sodankyla_cloudnet", "Sodankyla (EBAS FI0023R DMPS, 134 km)"),
}


def ts(d):
    return pd.Timestamp(d).normalize()


def ebas_files(src, levels):
    import requests
    from ebas_psd_search import ebas_catalog, parse_ebas
    st, ins = src.split(":")
    out = []
    for n in ebas_catalog(requests.Session()):
        p = parse_ebas(n)
        if p and p["station"] == st and p["instrument"] == ins and p["is_psd"] and p["level"] in levels:
            out.append(p)
    return out


def arm_days(folder):
    return {ts(m.group(1)) for f in glob.glob(os.path.join(folder, "*.nc")) if (m := DAY.search(os.path.basename(f)))}


def plan(site, a):
    kind, src, rdir, stem, name = SPEC[site]
    if site in a.picks:
        kind, src = "ebas", a.picks[site]
    cat = {ts(f["measurementDate"]): f for f in file_list(site, "categorize", "1990-01-01", "2035-01-01")}
    der = {ts(f["measurementDate"]) for f in file_list(site, "der", "1990-01-01", "2035-01-01")}
    gen = set(cat) - der
    if kind == "arm":
        cov = arm_days(src)
        eb = []
    else:
        eb = ebas_files(src, a.levels)
        cov = {d for d in set(cat) | der for p in eb if ts(p["start"]) <= d <= ts(p["end"])}
        days = der | gen
        eb = [p for p in eb if any(ts(p["start"]) <= d <= ts(p["end"]) for d in days)]
    use = sorted(gen & cov)
    gb = sum(int(cat[d]["size"]) for d in use) / 1e9
    lwc = {ts(f["measurementDate"]) for f in file_list(site, "lwc", "1990-01-01", "2035-01-01")}
    print(f"=== {site}: {kind} {src}; portal der {len(der)} days ({len(der & cov)} with PSD); categorize without der "
          f"{len(gen)}, with PSD {len(use)}" + (f" ({use[0].date()} to {use[-1].date()})" if use else "")
          + f"; {len(set(use) & lwc)} of those with a portal lwc file (likely yield: no lwc usually means no LWP)"
          + f"; categorize download {gb:.1f} GB" + (f"; {len(eb)} EBAS files" if kind == "ebas" else ""), flush=True)
    return dict(kind=kind, src=src, rdir=rdir, stem=stem, name=name, cat=[cat[d] for d in use], days=use, ebas=eb,
                derdays=sorted(der & cov))


def plan_file(site):
    return f"results/cloudnet_gen/{site}_plan.json"


def save_plan(site, p):
    os.makedirs("results/cloudnet_gen", exist_ok=True)
    q = {k: p[k] for k in ("kind", "src", "rdir", "stem", "name")}
    q["days"] = [str(d.date()) for d in p["days"]]
    q["ebas"] = [{"file": e["file"]} for e in p["ebas"]]
    json.dump(q, open(plan_file(site), "w"), indent=1)


def load_plan(site):
    if not os.path.exists(plan_file(site)):
        sys.exit(f"No {plan_file(site)}: run --stage download for {site} on the login node first")
    return json.load(open(plan_file(site)))


def fetch(url, dest, size=None):
    if os.path.exists(dest) and (size is None or os.path.getsize(dest) == int(size)):
        return "have"
    part = dest + ".part"
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=600) as r, open(part, "wb") as fh:
                while chunk := r.read(1 << 20):
                    fh.write(chunk)
            os.replace(part, dest)
            return "got"
        except Exception as e:
            if attempt == 2:
                print(f"  failed {os.path.basename(dest)}: {e}", flush=True)
                return "failed"
            time.sleep(5)


def download(site, p):
    base = f"data/cloudnet/{site}"
    want = set(p["days"]) | set(p["derdays"])
    pick = lambda prod: [f for f in file_list(site, prod, "1990-01-01", "2035-01-01") if ts(f["measurementDate"]) in want]
    for prod, files in (("categorize_gen", p["cat"]), ("der", pick("der")), ("lwc", pick("lwc"))):
        os.makedirs(f"{base}/{prod}", exist_ok=True)
        st = {}
        for i, f in enumerate(files, 1):
            r = fetch(f["downloadUrl"], f"{base}/{prod}/{f['filename']}", f["size"])
            st[r] = st.get(r, 0) + 1
            if i % 50 == 0 or i == len(files):
                print(f"  {prod} {i}/{len(files)} {st}", flush=True)
    if p["kind"] == "ebas":
        os.makedirs(f"data/ebas/{site}", exist_ok=True)
        for e in p["ebas"]:
            print(f"  EBAS {fetch(THREDDS + e['file'], f'data/ebas/{site}/' + e['file'])}: {e['file']}", flush=True)


def run(cmd, log=None):
    print("  $", " ".join(cmd), flush=True)
    if log:
        with open(log, "w") as fh:
            return subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT).returncode
    return subprocess.run(cmd).returncode


def summary(path):
    if not os.path.exists(path):
        return ["(none)"]
    return [ln.rstrip() for ln in open(path, encoding="utf-8", errors="replace") if ln.startswith(("Using", "S(100", "D_Delta"))]


def build(site, p, jobs):
    base = f"data/cloudnet/{site}"
    gen_dir, all_dir = f"{base}/der_generated", f"{base}/der_all"
    run([sys.executable, "-u", "cloudnet_make_der.py", "--cat-dir", f"{base}/categorize_gen", "--der-dir", gen_dir,
         "--tag", site, "--jobs", str(jobs)])
    os.makedirs(all_dir, exist_ok=True)
    for f in glob.glob(f"{all_dir}/*.nc"):
        os.remove(f)
    have, n_portal, n_gen = set(), 0, 0
    for f in sorted(glob.glob(f"{base}/der/*.nc")):
        os.symlink(os.path.realpath(f), f"{all_dir}/{os.path.basename(f)}")
        have.add(os.path.basename(f)[:8]); n_portal += 1
    for f in sorted(glob.glob(f"{gen_dir}/*.nc")):
        if os.path.basename(f)[:8] not in have:
            os.symlink(os.path.realpath(f), f"{all_dir}/{os.path.basename(f)}")
            n_gen += 1
    print(f"  der: {n_portal} portal days + {n_gen} generated days", flush=True)
    if p["kind"] == "arm":
        psd, lab = [p["src"]], os.path.basename(p["src"]).upper()
    else:
        psd = sorted(f"data/ebas/{site}/{e['file']}" for e in p["ebas"] if os.path.exists(f"data/ebas/{site}/{e['file']}"))
        lab = f"EBAS {p['src'].split(':')[0]} {p['src'].split(':')[1].upper()}"
        if not psd:
            print("  !!! no EBAS files on disk; run --stage download first")
            return
    os.makedirs(p["rdir"], exist_ok=True)
    out = f"{p['rdir']}/{p['stem']}_gen.nc"
    cmd = [sys.executable, "-u", "cloudnet_build.py", "--der-dir", all_dir]
    if os.path.isdir(f"{base}/lwc"):
        cmd += ["--lwc-dir", f"{base}/lwc"]
    cmd += ["--psd", *psd, "--site-name", f"{p['name']} (Cloudnet portal + generated der, {lab})", "--out", out]
    if run(cmd, f"logs/{site}_cloudnet_gen_build.log") != 0 or not os.path.exists(out):
        print(f"  !!! build failed, see logs/{site}_cloudnet_gen_build.log")
        return
    ql = out.replace(".nc", "_quicklook.txt")
    run([sys.executable, "-u", "arm_ena_nd_pnsd.py", "quicklook", out, *QL], ql)
    old = [f for f in glob.glob(f"{p['rdir']}/*quicklook.txt") if "_gen" not in f]
    print(f"  current build ({', '.join(os.path.basename(f) for f in old) or 'none'}):")
    for f in old:
        for ln in summary(f):
            print("     ", ln)
    print("  with generated der:")
    for ln in summary(ql):
        print("     ", ln)


def inspect(site, p):
    import netCDF4
    pat = re.compile(r"inlet|interstitial|whole|cloud|impactor|cut|size_cut|hood", re.I)
    for e in p["ebas"][-1:]:
        print(f"  {e['file']}")
        with netCDF4.Dataset(DODS + e["file"]) as nc:
            for k in nc.ncattrs():
                v = str(nc.getncattr(k))
                if pat.search(k) or pat.search(v[:2000]):
                    for m in re.finditer(r'"?([^",{}]*(?:[Ii]nlet|[Ii]nterstitial|[Ww]hole|[Ii]mpactor|cut)[^",{}]*)"?\s*:\s*"?([^",{}]*)', v):
                        print(f"    {k}: {m.group(1).strip()} = {m.group(2).strip()}")
                    if len(v) < 300:
                        print(f"    {k} = {v}")
            for name, var in list(nc.variables.items())[:6]:
                for k in var.ncattrs():
                    v = str(var.getncattr(k))
                    if pat.search(k) or (pat.search(v) and len(v) < 300):
                        print(f"    {name}.{k} = {v[:300]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sites", nargs="+", required=True, choices=sorted(SPEC))
    ap.add_argument("--stage", choices=["plan", "download", "build", "inspect"], default="plan")
    ap.add_argument("--levels", nargs="+", default=["lev2"])
    ap.add_argument("--pick", nargs="*", default=[], help="site=STATION:instrument (EBAS) to override SPEC")
    ap.add_argument("--jobs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    a = ap.parse_args()
    a.picks = dict(x.split("=", 1) for x in a.pick)
    a.levels = {x.lower() for x in a.levels}
    os.makedirs("logs", exist_ok=True)
    for site in a.sites:
        if a.stage == "build":                       # compute node: no internet, use the plan saved by download
            p = load_plan(site)
            print(f"=== {site}: {p['kind']} {p['src']}; {len(p['days'])} categorize days to generate", flush=True)
            build(site, p, a.jobs)
            continue
        p = plan(site, a)
        if a.stage == "download":
            save_plan(site, p)
            download(site, p)
        elif a.stage == "inspect":
            if p["kind"] == "ebas":
                inspect(site, p)
            else:
                print("  (ARM folder, nothing to inspect)")


if __name__ == "__main__":
    main()
