#!/bin/bash
# One-shot LLM prior on the protein and antibody domains, then HARIBO + every baseline on it.
# The protein pool is protein_matched (212 assays with mutant names; the 186-assay `protein`
# cache has none), the same pool the 10-round agent ran on, so --agent compares them directly.
#
#   scripts/run_llm_prior_dense.sh                      # Claude Sonnet 5 (default)
#   MODEL=opus-5 EFFORT=low WORKERS=8 scripts/run_llm_prior_dense.sh
#   MODEL=qwen3-8b BASE_URL=http://localhost:8000/v1 scripts/run_llm_prior_dense.sh
#   SMOKE=1 scripts/run_llm_prior_dense.sh               # first task of each domain only
#
# Cost: about 1.8k requests on protein_matched (40 mutants each) and 3.1k on antibody
# (10 antibodies each). Existing priors under priors/<domain>/<model>/ are skipped, so an
# interrupted run resumes where it stopped. Refused / under-answered tasks are excluded.
set -e
cd "$(dirname "$0")/.."
PY=${PY:-python}
MODEL=${MODEL:-sonnet-5}
WORKERS=${WORKERS:-6}
JOBS=${JOBS:-16}
EXTRA=()
[ -n "$EFFORT" ] && EXTRA+=(--effort "$EFFORT")
[ -n "$BASE_URL" ] && EXTRA+=(--base_url "$BASE_URL")
if [[ "$MODEL" == sonnet* || "$MODEL" == opus* || "$MODEL" == haiku* || "$MODEL" == claude* ]] \
    && [ -z "$ANTHROPIC_API_KEY" ] && [ -f ~/.config/secrets/api_keys.env ]; then
  set -a; . ~/.config/secrets/api_keys.env; set +a
fi
TAG=$($PY -c "import sys; sys.path.insert(0, '.'); from haribo.llm import tag_of; print(tag_of('$MODEL'))")

for D in protein_matched antibody; do
  T=()
  if [ -n "$SMOKE" ]; then
    T=(--tasks "$($PY -c "import sys; sys.path.insert(0, '.'); from haribo.data import list_tasks; print(list_tasks('$D')[0])")")
  fi
  echo "=== $D: eliciting $MODEL prior -> priors/$D/$TAG/"
  $PY scripts/elicit_prior.py --domain $D --model "$MODEL" --workers $WORKERS "${EXTRA[@]}" "${T[@]}"
  AG=()
  [ -d "agents/$D/$TAG" ] && AG=(--agent "$TAG")
  echo "=== $D: HARIBO + baselines with the $TAG prior"
  $PY scripts/run_benchmark.py --domain $D --prior "$TAG" --jobs $JOBS "${AG[@]}" "${T[@]}"
done
