#!/usr/bin/env bash
# Start the OpenAI-compatible SparseGUI server (prefix cache, dense or sparse decoding).
#
#   bash scripts/serve.sh                                   # sparse, released Indexer, port 8000
#   bash scripts/serve.sh --kv-offload                      # KV cache in host memory
#   INDEXER=runs/indexer/indexer.pt bash scripts/serve.sh   # your own checkpoint
#   ATTN=dense bash scripts/serve.sh                        # dense reference
#
# Environment variables (all optional):
#   MODEL     checkpoint dir or Hugging Face id   (default meituan/EvoCUA-8B-20260105)
#   ATTN      sparse | dense                      (default sparse)
#   INDEXER   Indexer: Hub id, released folder or .pt
#             (default M-Ma/SparseGUI-Indexer/evocua-8b-20260105, downloaded on first use)
#   RESIDENT  resident-set JSON                   (default: the one stored with the checkpoint)
#   DEVICE    GPU                                 (default cuda:0)
#   PORT      port                                (default 8000)
#   SLOTS     sessions kept resident at once      (default 1)
#   CAPACITY  tokens per session slot             (default 160000)
# Any further arguments are passed to `python -m sparsegui.serving.server`
# (see --help, or use --config configs/serve.yaml).
set -euo pipefail
cd "$(dirname "$0")/.."

MODEL="${MODEL:-meituan/EvoCUA-8B-20260105}"
ATTN="${ATTN:-sparse}"
INDEXER="${INDEXER:-M-Ma/SparseGUI-Indexer/evocua-8b-20260105}"
DEVICE="${DEVICE:-cuda:0}"
PORT="${PORT:-8000}"
SLOTS="${SLOTS:-1}"
CAPACITY="${CAPACITY:-160000}"

args=(--model "${MODEL}" --attn "${ATTN}" --device "${DEVICE}"
      --port "${PORT}" --session-slots "${SLOTS}" --session-capacity "${CAPACITY}")
if [[ "${ATTN}" == "sparse" ]]; then
    args+=(--indexer "${INDEXER}")
    if [[ -n "${RESIDENT:-}" ]]; then
        args+=(--resident "${RESIDENT}")
    fi
fi

export TOKENIZERS_PARALLELISM=false
exec python -m sparsegui.serving.server "${args[@]}" "$@"
