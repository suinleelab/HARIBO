# Data

This repository ships **no data**: no raw datasets, no built task files, no elicited priors, no
agent runs, no result files. What it ships is the code that builds them and two CSV indexes:

| file | what it is |
|---|---|
| `sources.csv` | every raw input: `group`, the `path` it is downloaded to under `raw/`, its `url`, size, licence, and what it is used for |
| `tasks.csv` | the paper's task list: `domain`, `task`, pool size, number of hits, per-round batch, eligibility, plus the assay metadata shown to the LLM (UniProt id, organism, property, measurement). Names and counts only — no features and no labels |

## Getting the data

```bash
python scripts/download_data.py gene         # CRISPR screens, STRING embedding, CEGv2  (~500 MB)
python scripts/download_data.py achilles     # DepMap Achilles, for the gene-search tool (~300 MB)
python scripts/download_data.py proteingym   # DMS assays + zero-shot scores            (~2 GB)
python scripts/download_data.py flab         # antibody developability assays (git clone)
python scripts/download_data.py lcbench      # AutoML learning curves                   (~1 GB)
```

Then build the task files the code reads (`data/<domain>/<task>.npz`, all git-ignored):

```bash
python scripts/prepare_data.py gene
python scripts/prepare_data.py protein --out_domain protein_matched   # 250 variants per assay, with mutant names
python scripts/prepare_data.py antibody                               # needs torch + transformers (ESM2)
python experiments/lcbench/prepare_lcbench.py
```

Every source keeps its own licence (`sources.csv`); check it before redistributing anything you
build here. Cite the upstream datasets — BioDiscoveryAgent's screen collection, ProteinGym, FLAb,
LCBench, STRING/Mashup, DepMap and Hart et al.'s CEGv2 — alongside this work.

## What a task file holds

`data/<domain>/<task>.npz`, read by `haribo.data.load_task`:

| array | shape | meaning |
|---|---|---|
| `Xp` | (n, d) | candidate features φ: PCA-50 of STRING (gene), of one-hot sequence (protein, antibody), 35 polynomial features (LCBench) |
| `y` | (n,) | measured outcome, higher is better |
| `is_hit` | (n,) bool | evaluation target only, never used for scoring |
| `names` | (n,) | gene symbol / mutant / antibody id / configuration id |
| `batch` | scalar | candidates per round (gene: 128; LCBench: 20; otherwise n // 20) |
| `prior_esm` | (n,) | foundation-model prior, where the domain has one |
| `meta_*` | scalar | assay identity for the LLM prompt |

Elicited priors (`priors/<domain>/<source>/<task>.json`) and agent runs
(`agents/<domain>/<model>/<task>.json`) are produced by `scripts/elicit_prior.py` and
`scripts/run_agent.py`; their formats are documented in `haribo/data.py`.

## Reproducing the pools exactly

`prepare_data.py` subsamples with a per-assay seed derived from the assay name, so a rebuild on
another machine gives the same pools. The paper's protein numbers use `protein_matched`
(215 assays × 250 variants); the 186-assay `protein` pool predates it and carries no mutant
names, so it cannot be used for LLM scoring.
