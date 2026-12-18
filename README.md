<div align="center">
	<h1>When to Trust Your AI Co-Scientist?<br>Learning Prior Reliability in Closed-Loop Bayesian Optimization</h1>
	<a href="https://arxiv.org/abs/2612.08735"><img src="https://img.shields.io/badge/arXiv-2612.08735-b31b1b" alt="arXiv"></a>
	<a href="https://suinleelab.github.io/HARIBO/"><img src="https://img.shields.io/badge/Project_Page-green" alt="Project Page"></a>
	<a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow" alt="License: MIT"></a>
	<a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.10%2B-blue" alt="Python 3.10+"></a>
	<p>
		<a href="https://sukwonyun.github.io/">Sukwon Yun</a><sup>*</sup>, <a href="https://jerry391.github.io/">Xiaojian Chen</a><sup>*</sup>,
		<a href="https://aims.cs.washington.edu/su-in-lee">Su-In Lee</a><br>
		University of Washington &nbsp;·&nbsp; <sup>*</sup> equal contribution<br>
		<b>ICLR 2027</b> &nbsp;·&nbsp; <b>MLCB 2026 Spotlight</b>
	</p>
</div>

![overview](https://suinleelab.github.io/HARIBO/static/images/HARIBO-demo.gif)

## News

- **2026.12**: Accepted at **ICLR 2027**.
- **2026.12**: [Paper released on arXiv](https://arxiv.org/abs/2612.08735); code released.
- **2026.11**: Presented the preliminary work as a **spotlight at MLCB 2026 in New York**.
- **2026.08**: Preliminary work accepted as an **MLCB 2026 spotlight**.

## Quick Start

Python 3.10 or newer.

```bash
git clone https://github.com/suinleelab/HARIBO.git
cd HARIBO

pip install -r requirements.txt   # numpy scipy scikit-learn pandas openai anthropic pytest
pytest -q tests/                  # 11 tests, ~10 s, no data needed
```

Optional extras: `torch transformers` for the ESM2 priors and the antibody task build, `vllm` for
serving open models.

```python
import numpy as np
from haribo import load_task, load_prior, run_task, haribo_fit

task = load_task("gene", "IFNG")          # data/gene/IFNG.npz: Xp, y, is_hit, names, batch
prior = load_prior(task, "qwen2.5-32b")   # priors/gene/qwen2.5-32b/IFNG.json, standardized

# the full closed loop: 10 rounds of `task.batch` candidates, averaged over seeds
curve = run_task(task, prior, "haribo", seeds=range(20), rounds=10)
print("cumulative hit recall:", np.round(curve, 3))

# or one fit on your own data: scores for the candidates, and the learned trust
rng = np.random.default_rng(0)
obs = rng.choice(task.n, task.batch, replace=False)      # round one, measured
cand = np.setdiff1d(np.arange(task.n), obs)
scores, w_pi = haribo_fit(task.Xp, prior, obs, cand, task.y)
print("learned trust w_pi =", round(w_pi, 3))            # >0 exploit, ~0 ignore, <0 invert
```

`haribo_fit` is the method, in about twenty lines: it is the only thing you need to put a prior of
your own into a ridge BO loop.

## Data

**This repository ships code only** — no raw datasets, no built task files, no elicited priors, no
agent runs, no results. Every input is a public download, listed with its URL and licence in
[`data/sources.csv`](data/sources.csv); the paper's task list (names, pool sizes, hit counts,
batches, assay metadata) is [`data/tasks.csv`](data/tasks.csv). See
[`data/README.md`](data/README.md) for the formats.

```bash
python scripts/download_data.py gene        # CRISPR screens, STRING embedding, CEGv2
python scripts/prepare_data.py gene         # -> data/gene/*.npz  (git-ignored)
```

Same for `protein` (ProteinGym), `antibody` (FLAb) and `lcbench`. The builds are seeded, so they
reproduce the paper's pools. Check each upstream licence before redistributing anything you build.

## Methods

All methods share the surrogate, loop, features, priors and seeds; they differ only in how the
prior's weight is set (`--methods`):

| name | prior weight | reference |
|---|---|---|
| `bo` | none (pure BO; random first batch) | |
| `prior` | the prior alone ("agent arm" / "FM arm") | |
| `blend` | fixed 1/2 | |
| `pibo` | decays with the round, beta/t | Hvarfner et al. 2022 |
| `bopro` | decays with data, n0/(n0+\|obs\|) | Souza et al. 2021 |
| `lgbo` | the model's self-reported confidence c (`--c 0.7`) | Yuan et al. 2026 |
| `lam_learned` | blend weight refit from labels each round, sign-free | ablation |
| **`haribo`** | **learned, unpenalized coefficient on the residualized prior** | ours |

Metric: cumulative hit recall after 10 rounds, 20 seeds, datasets as the replication unit. Batch:
128 genes per round on gene screens; `n // 20` on protein / antibody pools.

| domain | tasks | candidate | features φ | prior π | hits |
|---|---|---|---|---|---|
| `gene` | 6 CRISPR screens (+ Scharenberg22, motivating example only) | gene KO, ~15k | STRING d800 → PCA-50 | agent nomination | topmovers minus CEGv2 essentials |
| `protein_matched` | 212 ProteinGym DMS, 250 variants, with names | single mutant | one-hot → PCA-50 | ESM2-650M zero-shot | top 5% |
| `antibody` | 43 FLAb developability assays | VH+VL | one-hot → PCA-50 | ESM2 naturalness | top 5% |
| `lcbench` | 30 AutoML learning-curve datasets (`experiments/lcbench`) | MLP configuration | 7 hyperparameters + quadratics | LLM range/importance rules | top 5% |

Eligible tasks have ≥5 hits and a pool of ≥3 batches.

## Reproducing the Paper

CPU only, about 15 minutes once the data is built.

```bash
PY=python JOBS=16 scripts/reproduce_paper.sh                                 # all main tables -> results/*.json
python scripts/run_benchmark.py --domain protein --prior esm --adversarial   # or one setting
```

## Eliciting Priors from Other Models

Open models run behind vLLM; Claude needs `ANTHROPIC_API_KEY`.

```bash
CUDA_VISIBLE_DEVICES=0 scripts/serve_vllm.sh Qwen/Qwen3-8B 8000            # or Qwen2.5-7B/32B-Instruct
python scripts/elicit_prior.py --domain gene --model qwen3-8b --base_url http://localhost:8000/v1
python scripts/elicit_prior.py --domain gene --model sonnet-5 --workers 6
python scripts/elicit_prior.py --domain protein_matched --model sonnet-5 --effort low --workers 8
python scripts/run_benchmark.py --domain gene --prior qwen3-8b             # priors/gene/qwen3-8b/
MODEL=sonnet-5 scripts/run_llm_prior_dense.sh     # protein_matched + antibody, elicit then benchmark
```

Presets (`haribo/llm/__init__.py`): `qwen2.5-7b`, `qwen2.5-32b`, `qwen3-8b`, `qwen3-32b` (Qwen3
thinking off), `sonnet-5`, `sonnet-5.5`, `opus-5`, `opus-5.5`, `haiku-4.5`. Any other id works
too: `claude-*` goes to the Anthropic API, `gpt-*` to OpenAI, anything else to the vLLM endpoint
(`--base_url`, comma-separate several servers for round-robin, or `$HARIBO_VLLM_URL`). Every prior
and agent record stores its request and token counts.

- **gene**: round one of the BioDiscoveryAgent harness (`perturb-genes-brief`, no tools) — prompt
  text, top-up ("Please add N more genes"), and fallbacks ported verbatim; the prior is the
  nominated-gene indicator.
- **protein / antibody**: the model rates every candidate 0-10; omissions are re-asked, then
  median-imputed, and a task answered below 50% is not saved. Protein scoring needs mutant names
  and the protein's identity, which the `protein_matched` pools carry (the 186-assay `protein`
  pool does not).

The re-querying agent baseline, asked again every round, is `scripts/run_agent.py`:

```bash
python scripts/run_agent.py --domain gene --model qwen2.5-32b --base_url http://localhost:8001/v1
python scripts/run_benchmark.py --domain protein_matched --prior esm --methods bo,haribo --agent sonnet-5
```

Refusals are excluded and listed, never random-filled (a refused agent would otherwise score as
random search). Claude Opus 5 refuses most protein assays once measured feedback is in the prompt;
that run is reported as unavailable in the paper.

## Repository Map

- `haribo/surrogate.py`: ridge surrogate and the HARIBO partial-ridge fit — the method itself.
- `haribo/methods.py`: HARIBO and every baseline, in one scoring function.
- `haribo/loop.py`: the closed loop — propose a batch, measure, refit.
- `haribo/data.py`: tasks, priors and agent runs on disk, with the file formats.
- `haribo/stats.py`: per-dataset aggregation and the paired Wilcoxon test.
- `haribo/llm/`: one client for vLLM (Qwen) and Claude, with model presets.
- `haribo/priors/`: eliciting a prior — BDA round one (gene), 0-10 scoring (protein, antibody),
  ESM2 foundation-model priors.
- `haribo/agents/`: the re-querying 10-round co-scientist baseline.
- `scripts/download_data.py`, `scripts/prepare_data.py`: fetch the public datasets and build the
  task files.
- `scripts/run_benchmark.py`, `scripts/reproduce_paper.sh`: the benchmark and the paper's tables.
- `scripts/elicit_prior.py`, `scripts/run_agent.py`, `scripts/serve_vllm.sh`: priors and agents
  from any model.
- `scripts/plots/`: summary and recall-curve figures.
- `experiments/`: tool-augmented prior revision, the LCBench AutoML study and the per-round agent
  tool ablation, each with its own README.
- `data/sources.csv`, `data/tasks.csv`: where every dataset comes from, and the task list.
- `tests/`: surrogate math, the loop, parsers and backends.

## Citation

If you use HARIBO in academic or industrial research, please cite:

```bibtex
@inproceedings{yun2027haribo,
  title     = {When to Trust Your {AI} Co-Scientist? Learning Prior Reliability in
               Closed-Loop Bayesian Optimization},
  author    = {Yun, Sukwon and Chen, Xiaojian and Lee, Su-In},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```

## Related Project

The gene-screen setting and the round-one agent harness build on
[BioDiscoveryAgent](https://github.com/snap-stanford/BioDiscoveryAgent). We encourage readers to
check it out if you have not already.

## License

- **Code**: MIT License, see [`LICENSE`](LICENSE).
- **Data**: not redistributed here. Every dataset the code downloads keeps its own licence, listed
  per file in [`data/sources.csv`](data/sources.csv).

## Acknowledgements

The benchmark is built on public work: the CRISPR screen collection and round-one agent harness of
[BioDiscoveryAgent](https://github.com/snap-stanford/BioDiscoveryAgent),
[ProteinGym](https://proteingym.org) and its zero-shot scores,
[FLAb](https://github.com/Graylab/FLAb), [LCBench](https://github.com/automl/LCBench), the
STRING/Mashup network embedding, DepMap Achilles, and the CEGv2 core-essential gene set.
