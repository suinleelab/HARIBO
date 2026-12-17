# Additional experiments

Four studies beyond the main benchmark, each self-contained and each driven by a locally served
open model (Qwen2.5-32B-Instruct in the paper) behind an OpenAI-compatible endpoint. They write
their outputs into their own `results/`, `runs/` and `figures/` directories, all git-ignored.

| directory | question |
|---|---|
| `tool_augment/` | given measured data **and tools**, can an LLM fix the prior it gave before the first experiment? Genes (`revise.py`) and the dense 0-10 scoring domains (`revise_all.py`) |
| `lcbench/` | does the picture hold outside biology? LCBench AutoML: one-shot range/importance prior, re-querying agent, and the same tool-augmented revision |
| `agent_ablation/` | per-round agent baseline with and without tools, every tool alone and in groups, across all four domains |
| the `make_*.py` scripts | figures and tables from whatever results exist |

## Serving a model

Any OpenAI-compatible endpoint works; the paper used vLLM on one GPU per server:

```bash
CUDA_VISIBLE_DEVICES=0 scripts/serve_vllm.sh Qwen/Qwen2.5-32B-Instruct 8000
export HARIBO_VLLM_URL=http://127.0.0.1:8000/v1          # comma-separate several servers
```

Scripts take `--base_url` as well. `common/pool_llm.py` spreads requests over every endpoint in
`$HARIBO_VLLM_URL` (or one URL per line in `$HARIBO_ENDPOINTS`), retries a request that hits a
dead server on another, and waits rather than failing when none is up — so a run survives losing
a GPU. Every run is skip-if-exists: re-launching resumes where it stopped.

## tool_augment/

(1) is the paper's one-shot prior. The model then sees measured feedback and, in the `tools` arm,
BDA-style tools (Gene Search over DepMap Achilles, Reactome pathways, STRING Feature Neighbors,
Model Ranking = the BO surrogate itself; for proteins and antibodies ESM score/ranking, mutation
or sequence properties, position data), at most 4 calls per answer and 5 tool answers. It then
produces (2): 128 new genes, or a re-score of every untested candidate.

```bash
python tool_augment/revise.py --screens IFNG,IL2 --reps 5 --workers 10        # genes
python tool_augment/evaluate.py                                               # -> results/tool_augment_report.md
python tool_augment/revise_all.py --domain protein_matched --workers 16       # dense domains
python tool_augment/revise_all.py --domain antibody --repr sequence --tag antibody_fullseq
python tool_augment/evaluate_dense.py --domain antibody --workers 16
```

Arms: `notools`, `tools`, `only_<tool>`, `group_domain`, `group_stat` (`--arms`). Two antibody
representations are kept apart because the conclusion differs between them: compact diff
fingerprints (`results/revisions/antibody/`) and full VH/VL sequences
(`results/revisions/antibody_fullseq/`, ~15x the tokens).
`repair_scores.py --tag <tag>` re-parses saved transcripts into existing records without new
model calls; it backs each record up and never lowers its coverage.

## lcbench/

```bash
python lcbench/prepare_lcbench.py                      # 30 tasks from raw/lcbench (5 tie-saturated excluded)
python lcbench/llm_lcbench.py prior --workers 16       # one request per dataset: ranges + importances
python lcbench/llm_lcbench.py agent --reps 3           # re-querying agent baseline
python lcbench/run_lcbench.py --batch 20               # every method, 20 seeds; --adversarial flips the prior
python lcbench/revise_lcbench.py --reps 3              # tool-augmented revision, AutoML flavour
```

Candidates are the 2000 MLP configurations; φ is 7 unit-scaled hyperparameters plus squares and
products; hits are the top 5% by final validation accuracy; batch 20 (10% of the pool over ten
rounds) or 10. The dataset's name is withheld from the model — it sees meta-features only.

## agent_ablation/

The re-queried agent (asked again every round, ten rounds) with and without the same tools:

```bash
python agent_ablation/run.py --base_url http://127.0.0.1:8000/v1     # all domains, all arms
python agent_ablation/run.py --dry                                   # what is left to run
python agent_ablation/evaluate.py                                    # curves + figures
AGENT_ABL_RUNS=/tmp/x python agent_ablation/run.py --fake --tasks IFNG --reps 1   # CPU smoke test
```

`--fake` runs a scripted LLM, so the harness can be exercised without a GPU. The no-tool arm is
the paper's agent baseline unchanged.

## Figures

```bash
python make_figures.py              # tool-augment panels and the LCBench figure
python make_ablation_figures.py     # per-tool ablation, one figure per domain
python make_ablation_curves.py      # the same ablation as recall curves
python gene_seed_curves.py          # per-seed gene curves feeding the per-screen intervals
python make_tool_ablation_figs.py   # agent tool ablation (reads agent_ablation/results/source_data.csv)
```

Each one skips what has not been run yet, so they can be re-run as results accumulate.
