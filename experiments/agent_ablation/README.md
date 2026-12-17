# Per-round agent tool ablation (all four domains)

The re-queried agent baseline (LLM asked every round, 10 rounds) with and without the tools of
`experiments/tool_augment`, in the spirit of the BioDiscoveryAgent tool ablation.

| domain | agent (no-tool arm = paper baseline, unchanged) | tasks | seeds | tools |
|---|---|---|---|---|
| gene | `haribo.agents.gene_bda.run_bda`, 128 genes / round | 6 screens | 2 | Gene Search, Reactome Pathways, Feature Neighbors, Model Ranking |
| protein_matched | `haribo.agents.pool_agent.run_pool_agent`, n//20 / round | 212 assays | 1 | ESM Score, ESM Ranking, Mutation Properties, Position Data, FN, MR |
| antibody | same (pools <= 1200) | 36 assays | 1 | ESM Naturalness, ESM Ranking, Sequence Properties, FN, MR |
| lcbench | `experiments/lcbench/llm_lcbench.run_agent`, 20 configs / round | 30 datasets | 3 | Model Ranking, FN, Hyperparameter Profile, Config Lookup |

Arms: `notools`, `tools` (all), `only_<tool>`, `group_domain`, `group_stat` (FN + MR = the BO
features / surrogate). A tool arm uses the same prompt plus, every round, the tool lines and tool
implementations of tool_augment (gene: `revise.TOOL_PROMPT`/`Tools`; dense: `tools_lib.TaskTools`;
LCBench: `revise_lcbench.LcbTools`), BDA-style, up to 5 answers with tool calls x 4 calls per round,
on the data measured so far. Qwen2.5-32B-Instruct throughout.

    export HARIBO_VLLM_URL=http://127.0.0.1:8000/v1   # or --base_url; several, comma-separated
    python agent_ablation/run.py                  # every (domain, task, seed, arm), skip-if-exists
    python agent_ablation/run.py --dry            # what is left
    python agent_ablation/evaluate.py             # curves + figures from whatever exists
    AGENT_ABL_RUNS=/tmp/x python agent_ablation/run.py --fake --tasks IFNG --reps 1   # CPU smoke test

Files: `agents.py` (harnesses), `run.py` (driver), `evaluate.py` (references HARIBO / BO with the Qwen prior on the same tasks;
figures in `results/figures/`). Runs: `runs/<domain>/<arm>/<task>__s<seed>.json`.
