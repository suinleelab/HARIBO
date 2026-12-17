"""Download the public raw datasets listed in data/sources.csv, then build the task files.

    python scripts/download_data.py gene          # ~500 MB: CRISPR screens, STRING, CEGv2
    python scripts/download_data.py achilles      # ~300 MB: DepMap Achilles (gene-search tool)
    python scripts/download_data.py lcbench       # ~340 MB zipped, ~1 GB unzipped
    python scripts/download_data.py proteingym    # ~2 GB: DMS assays + zero-shot scores
    python scripts/download_data.py flab          # antibody developability CSVs (git clone)
    python scripts/download_data.py all

Everything lands under `raw/` (override with --dest or $HARIBO_RAW). Nothing here is
redistributed by this repository; each source keeps its own licence, listed in
`data/sources.csv`. After downloading, build the `data/<domain>/*.npz` task files with
`scripts/prepare_data.py`.
"""
import argparse
import csv
import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
SOURCES = os.path.join(REPO, "data", "sources.csv")
UA = {"User-Agent": "haribo-download/1.0"}


def rows(group=None):
    with open(SOURCES) as f:
        for r in csv.DictReader(f):
            if group is None or r["group"] == group:
                yield r


def fetch(url, path, expect_bytes=None):
    if os.path.exists(path) and (not expect_bytes or os.path.getsize(path) == int(expect_bytes)):
        print(f"  have {os.path.relpath(path, REPO)}")
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    print(f"  get  {os.path.relpath(path, REPO)}  <- {url}", flush=True)
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req) as r, open(path + ".part", "wb") as out:
        shutil.copyfileobj(r, out)
    os.replace(path + ".part", path)
    return path


def normalize_ground_truth(path):
    """Upstream ships one screen with a positional header; the loader wants Gene,Score."""
    with open(path) as f:
        head = f.readline().strip()
    if head != "Gene,Score":
        with open(path) as f:
            body = f.read().split("\n", 1)[1]
        with open(path, "w") as f:
            f.write("Gene,Score\n" + body)
        print(f"       header {head!r} -> 'Gene,Score'")


def unzip(path, dest, member=None):
    with zipfile.ZipFile(path) as z:
        names = [member] if member else z.namelist()
        for n in names:
            if not os.path.exists(os.path.join(dest, n)):
                print(f"  unzip {n}", flush=True)
                z.extract(n, dest)


def gene(dest):
    for r in rows("gene"):
        p = fetch(r["url"], os.path.join(dest, r["path"]), r["bytes"] or None)
        if os.path.basename(p).startswith("ground_truth_"):
            normalize_ground_truth(p)
    print("\nnext: python scripts/prepare_data.py gene --string", os.path.join(dest, "string"))


def achilles(dest):
    for r in rows("achilles"):
        fetch(r["url"], os.path.join(dest, r["path"]), r["bytes"] or None)
    print("\nused by the agents' gene-search tool ($HARIBO_ACHILLES, default raw/gene/achilles.csv)")


def lcbench(dest):
    for r in rows("lcbench"):
        p = fetch(r["url"], os.path.join(dest, r["path"]), r["bytes"] or None)
        if p.endswith(".zip"):
            unzip(p, os.path.dirname(p))
    print("\nnext: python experiments/lcbench/prepare_lcbench.py")


def proteingym(dest):
    for r in rows("proteingym"):
        p = fetch(r["url"], os.path.join(dest, r["path"]), r["bytes"] or None)
        if p.endswith(".zip"):
            unzip(p, os.path.join(dest, "proteingym"))
    print("\nnext: python scripts/prepare_data.py protein --proteingym",
          os.path.join(dest, "proteingym"), "--out_domain protein_matched")


def flab(dest):
    d = os.path.join(dest, "flab")
    if os.path.isdir(d):
        print(f"  have {os.path.relpath(d, REPO)}")
    else:
        url = next(rows("flab"))["url"]
        print(f"  git clone {url}", flush=True)
        subprocess.run(["git", "clone", "--depth", "1", url, d], check=True)
    print("\nnext: python scripts/prepare_data.py antibody --flab", os.path.join(d, "data"))


GROUPS = {"gene": gene, "achilles": achilles, "lcbench": lcbench,
          "proteingym": proteingym, "flab": flab}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("group", choices=list(GROUPS) + ["all"])
    ap.add_argument("--dest", default=os.environ.get("HARIBO_RAW") or os.path.join(REPO, "raw"))
    a = ap.parse_args()
    for g in (list(GROUPS) if a.group == "all" else [a.group]):
        print(f"== {g}")
        try:
            GROUPS[g](a.dest)
        except Exception as e:                                   # keep going with the rest
            print(f"  FAILED ({type(e).__name__}: {e})", file=sys.stderr)
