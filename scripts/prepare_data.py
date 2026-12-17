"""Build tasks from the raw public datasets (no research-repo caches needed).

gene      raw/gene/ (screens, downloaded by scripts/download_data.py) + STRING mashup d800
protein   ProteinGym DMS substitutions + its precomputed zero-shot scores (ESM2 prior)
antibody  FLAb CSVs + ESM2-650M naturalness (torch + transformers; GPU recommended)

  python scripts/download_data.py gene                 # raw inputs first (data/sources.csv)
  python scripts/prepare_data.py gene --string raw/string
  python scripts/prepare_data.py protein --proteingym raw/proteingym --out_domain protein_matched
  python scripts/prepare_data.py antibody --flab raw/flab/data

Protein pools are subsampled to `--n_var` single mutants with a per-assay seed, so a build is
reproducible on its own (the shipped data/protein* pools are the paper's exact ones).
"""
import argparse
import glob
import json
import os
import sys
import zlib

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from haribo.data import REPO  # noqa: E402
from haribo.priors.esm import Naturalness, protein_prior  # noqa: E402

AA = "ACDEFGHIKLMNPQRSTVWY"
GENE = ["IFNG", "IL2", "Steinhart_crispra_GD2_D22", "Carnevale22_Adenosine", "Sanchez21",
        "Sanchez21_down", "Scharenberg22"]


def savez(path, **arrs):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, **arrs)


def string_features(d):
    names = open(os.path.join(d, "string_human_genes.txt")).read().split()
    vecs = np.loadtxt(os.path.join(d, "string_human_mashup_vectors_d800.txt"), dtype=np.float32)
    return names, vecs


def build_gene(screen, raw, feats):
    """STRING(d800) -> standardize -> PCA-50; y = z(|LFC|); hits = topmovers minus CEGv2."""
    fnames, fvecs = feats
    fidx = {g: i for i, g in enumerate(fnames)}
    gt = pd.read_csv(os.path.join(raw, f"ground_truth_{screen}.csv"), index_col=0)
    top = set(np.load(os.path.join(raw, f"topmovers_{screen}.npy"), allow_pickle=True).tolist())
    ess = set(pd.read_csv(os.path.join(raw, "CEGv2.txt"), delimiter="\t")["GENE"].tolist())
    genes = [g for g in gt.index if g in fidx]
    X = np.stack([fvecs[fidx[g]] for g in genes]).astype(np.float32)
    y = np.abs(gt["Score"].loc[genes].values.astype(np.float32))
    X = (X - X.mean(0)) / (X.std(0) + 1e-8)
    y = (y - y.mean()) / (y.std() + 1e-8)
    Xp = PCA(50, random_state=0).fit_transform(X).astype(np.float32)
    is_top = np.array([g in top for g in genes])
    is_ess = np.array([g in ess for g in genes])
    meta = json.load(open(os.path.join(raw, "task_prompts", f"{screen}.json")))
    return dict(Xp=Xp, y=y.astype(np.float32), is_hit=is_top & ~is_ess,
                is_ess=is_ess, names=np.array(genes), batch=np.array(128),
                meta_task=np.array(meta["Task"]), meta_measurement=np.array(meta["Measurement"]))


def protein_meta(ref, name):
    """Protein identity for the LLM scoring prompt, from the ProteinGym reference table."""
    if ref is None or name not in ref.index:
        return {}
    r = ref.loc[name]
    return dict(meta_name=np.array(str(r.get("molecule_name", name))),
                meta_uniprot=np.array(str(r.get("UniProt_ID", ""))),
                meta_organism=np.array(str(r.get("source_organism", r.get("taxon", "")))),
                meta_assay=np.array(str(r.get("selection_assay", ""))),
                meta_seltype=np.array(str(r.get("coarse_selection_type", ""))))


def flab_process(csv, min_n=100, pool_cap=4000):
    """The paper's FLAb filtering, row for row (flab_prior.py / antibody_llm_arm.process)."""
    df = pd.read_csv(csv)
    if not {"heavy", "light", "fitness"}.issubset(df.columns):
        return None
    df = df.dropna(subset=["heavy", "light", "fitness"]).reset_index(drop=True)
    for c in ("heavy", "light"):
        df[c] = df[c].astype(str).str.upper().str.replace(r"[^A-Z]", "", regex=True)
    df = df[(df["heavy"].str.len() > 50) & (df["light"].str.len() > 50)].reset_index(drop=True)
    df = df.drop_duplicates(subset=["heavy", "light"]).reset_index(drop=True)
    if len(df) < min_n:
        return None
    if len(df) > pool_cap:
        df = df.sample(pool_cap, random_state=0).reset_index(drop=True)
    return df


def onehot_pca(seq_lists, ncomp=50):
    """One-hot encode each sequence column group (e.g. [heavy], [light]) and PCA to `ncomp`."""
    idx = {a: i for i, a in enumerate(AA)}
    blocks = []
    for seqs in seq_lists:
        L = max(len(s) for s in seqs)
        M = np.zeros((len(seqs), L, len(AA)), np.float32)
        for r, s in enumerate(seqs):
            for c, a in enumerate(s[:L]):
                if a in idx:
                    M[r, c, idx[a]] = 1.0
        blocks.append(M.reshape(len(seqs), -1))
    X = np.concatenate(blocks, axis=1)
    k = min(ncomp, X.shape[0] - 1, X.shape[1])
    return PCA(k, random_state=0).fit_transform(X).astype(np.float32)


def gene(a):
    feats = string_features(a.string)
    for s in GENE:
        d = build_gene(s, os.path.join(a.raw, "gene"), feats)
        savez(os.path.join(REPO, "data", "gene", f"{s}.npz"), **d)
        print(f"  {s}: n={len(d['y'])} hits={int(d['is_hit'].sum())}")


def protein(a):
    dms = os.path.join(a.proteingym, "DMS_substitutions", "DMS_ProteinGym_substitutions")
    ref = pd.read_csv(os.path.join(a.proteingym, "DMS_substitutions_reference.csv")).set_index("DMS_id")
    zs_root = os.path.join(a.proteingym, "zero_shot")
    files = sorted(glob.glob(os.path.join(dms, "*.csv")))
    if a.assays:
        files = [f for f in files if os.path.basename(f)[:-4] in set(a.assays.split(","))]
    for f in files:
        name = os.path.basename(f)[:-4]
        df = pd.read_csv(f).dropna(subset=["DMS_score", "mutated_sequence"])
        df = df[~df["mutant"].str.contains(":")].reset_index(drop=True)      # singles only
        if len(df) < 60:
            continue
        if len(df) > a.n_var:
            rng = np.random.default_rng(zlib.crc32(name.encode()))
            df = df.iloc[np.sort(rng.choice(len(df), a.n_var, replace=False))].reset_index(drop=True)
        esm = protein_prior(df["mutant"].tolist(), name, zs_root)
        if esm is None:
            print(f"  skip {name}: no zero-shot scores"); continue
        y = df["DMS_score"].values.astype(np.float32)
        d = dict(Xp=onehot_pca([df["mutated_sequence"].tolist()]), y=y,
                 is_hit=y >= np.quantile(y, 0.95), prior_esm=esm,
                 names=np.array(df["mutant"].tolist()), **protein_meta(ref, name))
        savez(os.path.join(REPO, "data", a.out_domain, f"{name}.npz"), **d)
        print(f"  {name}: n={len(y)}", flush=True)


def antibody(a):
    scorer = Naturalness()
    for f in sorted(glob.glob(os.path.join(a.flab, "*", "*.csv"))):
        prop = f.split(os.sep)[-2]
        name = f"{prop}__{os.path.basename(f)[:-4]}"
        df = flab_process(f)
        if df is None:
            continue
        y = df["fitness"].values.astype(np.float32)
        if np.nanstd(y) < 1e-9 or len(np.unique(y)) < 10:
            continue
        is_hit = y >= np.quantile(y, 0.95)
        if is_hit.sum() < 5:
            continue
        heavy, light = df["heavy"].tolist(), df["light"].tolist()
        d = dict(Xp=onehot_pca([heavy, light]), y=y, is_hit=is_hit,
                 prior_esm=scorer(heavy) + scorer(light), heavy=np.array(heavy),
                 light=np.array(light), names=np.array([f"Ab{i:04d}" for i in range(len(y))]),
                 meta_property=np.array(prop))
        savez(os.path.join(REPO, "data", "antibody", f"{name}.npz"), **d)
        print(f"  {name}: n={len(y)}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("domain", choices=["gene", "protein", "antibody"])
    raw = os.environ.get("HARIBO_RAW") or os.path.join(REPO, "raw")
    ap.add_argument("--raw", default=raw, help="where scripts/download_data.py put the raw inputs")
    ap.add_argument("--string", default=os.path.join(raw, "string"))
    ap.add_argument("--proteingym", default=os.path.join(raw, "proteingym"))
    ap.add_argument("--flab", default=os.path.join(raw, "flab", "data"))
    ap.add_argument("--n_var", type=int, default=400)
    ap.add_argument("--assays", default=None, help="protein: comma list of DMS ids")
    ap.add_argument("--out_domain", default="protein_raw",
                    help="protein: data/<out_domain>/ (kept apart from the paper's pools)")
    a = ap.parse_args()
    {"gene": gene, "protein": protein, "antibody": antibody}[a.domain](a)
