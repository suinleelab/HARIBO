#!/bin/bash
# Serve an open co-scientist model behind an OpenAI-compatible endpoint.
#
#   CUDA_VISIBLE_DEVICES=0 scripts/serve_vllm.sh Qwen/Qwen2.5-7B-Instruct 8000
#   CUDA_VISIBLE_DEVICES=1 scripts/serve_vllm.sh Qwen/Qwen3-8B            8002
#   CUDA_VISIBLE_DEVICES=2 scripts/serve_vllm.sh Qwen/Qwen2.5-32B-Instruct 8001
#
# then pass --base_url http://localhost:<port>/v1 (several, comma-separated, are used
# round-robin). One H200/H100-80GB holds the 32B model at TP=1; TP=1 is also the most
# reliable setting (TP=2 needs `ninja` on PATH for FlashInfer JIT).
# Env: HF_HOME (model cache), VLLM_MAX_MODEL_LEN (default 16384), VLLM_GPU_UTIL (0.90), TP (1).
set -euo pipefail
MODEL="${1:?model id, e.g. Qwen/Qwen2.5-32B-Instruct}"
PORT="${2:-8000}"
exec vllm serve "$MODEL" \
    --served-model-name "$MODEL" \
    --tensor-parallel-size "${TP:-1}" \
    --host 0.0.0.0 --port "$PORT" \
    --max-model-len "${VLLM_MAX_MODEL_LEN:-16384}" \
    --gpu-memory-utilization "${VLLM_GPU_UTIL:-0.90}" \
    --dtype bfloat16
