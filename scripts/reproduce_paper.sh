#!/bin/bash
# Regenerate the paper's main tables from the shipped data/, priors/ and agents/.
# CPU only. Results land in results/*.json; summaries are printed.
set -e
cd "$(dirname "$0")/.."
PY=${PY:-python}
J=${JOBS:-16}
ALL=bo,prior,blend,pibo,bopro,lgbo,lam_learned,haribo
# Table 2: one LLM co-scientist prior across three domains
for M in qwen2.5-7b qwen2.5-32b sonnet-5 opus-5; do
  $PY scripts/run_benchmark.py --domain gene --prior $M --methods bo,prior,blend,haribo --agent $M --jobs $J
done
$PY scripts/run_benchmark.py --domain protein  --prior qwen2.5-32b --methods bo,prior,blend,haribo --jobs $J
$PY scripts/run_benchmark.py --domain antibody --prior qwen2.5-32b --methods bo,prior,blend,haribo --jobs $J
# Table 3: good and adversarial foundation-model prior, every baseline
$PY scripts/run_benchmark.py --domain protein  --prior esm --methods $ALL --jobs $J
$PY scripts/run_benchmark.py --domain protein  --prior esm --methods $ALL --adversarial --jobs $J
$PY scripts/run_benchmark.py --domain antibody --prior esm --methods $ALL --jobs $J
$PY scripts/run_benchmark.py --domain antibody --prior esm --methods $ALL --adversarial --jobs $J
# Efficiency section: one elicitation round + HARIBO vs the 10-round agent, scored on the
# pools the agent can be prompted on (protein_matched: 212 assays with mutant names; antibody:
# the 36 of 43 assays that fit one prompt). Both the LLM prior and the ESM2 prior are shown.
for M in qwen2.5-32b sonnet-5; do
  for P in qwen2.5-32b esm; do
    $PY scripts/run_benchmark.py --domain protein_matched --prior $P --methods bo,haribo --agent $M --jobs $J --suffix __agent_$M
    $PY scripts/run_benchmark.py --domain antibody --prior $P --methods bo,haribo --agent $M --jobs $J --suffix __agent_$M
  done
done
