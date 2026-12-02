#!/usr/bin/env bash
set -euo pipefail

# Requires vLLM installed from https://github.com/yxing-bj/vllm and transformers==4.57.1
MODEL="${1:-Multilingual-Multimodal-NLP/LoopCoder-V2}"
PORT="${PORT:-8080}"
TP="${TP:-1}"
DP="${DP:-1}"

vllm serve "${MODEL}" --port "${PORT}" \
    --max-num-batched-tokens 8192 --max-num-seqs 512 -tp "${TP}" -dp "${DP}" --trust-remote-code \
    --cudagraph-capture-sizes 1 2 4 8 12 16 24 32
