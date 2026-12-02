#!/usr/bin/env bash
set -euo pipefail

# Supported natively in upstream vLLM (https://github.com/vllm-project/vllm/pull/31575)
VARIANT="${1:-instruct}"
TP="${TP:-8}"
PORT="${PORT:-8080}"

case "${VARIANT}" in
  instruct)
    MODEL="${MODEL:-IQuestLab/IQuest-Coder-V1-40B-Loop-Instruct}"
    vllm serve "${MODEL}" \
      --port "${PORT}" \
      --tensor-parallel-size "${TP}" \
      --tool-parser qwen3 \
      --trust-remote-code
    ;;
  thinking)
    MODEL="${MODEL:-IQuestLab/IQuest-Coder-V1-40B-Loop-Thinking}"
    vllm serve "${MODEL}" \
      --port "${PORT}" \
      --tensor-parallel-size "${TP}" \
      --reasoning-parser qwen3 \
      --tool-parser qwen3_coder \
      --trust-remote-code
    ;;
  *)
    echo "Usage: $0 [instruct|thinking]" >&2
    exit 1
    ;;
esac
