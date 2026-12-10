#!/usr/bin/env bash
# Inkling 2 Mini UD-Q4_K_XL on the RTX 4060 via PolyStrata: 64k context, Q8_0 KV cache in VRAM
# (no RAM streaming), CPU vision, drafting off.
set -euo pipefail
set -m

POLYSTRATA_ROOT='/home/hnvcam/Workplace/PolyStrata/terminal'

if [[ "${1:-}" == '--help' || "${1:-}" == '-h' ]]; then
    cat <<'HELP'
Usage: inkling2.sh
Starts Inkling 2 Mini UD-Q4_K_XL on the RTX 4060 with PolyStrata's strata-poly engine.
Settings: ~/Workplace/PolyStrata/terminal/strata-inkling-ud-q4_k_xl.json
  64k context, KV cache in Q8_0 kept fully in VRAM, small-card flags
  (--attn-requant q5_k --loop-bf16 --tail-skip 4), CPU vision, drafting off.
Model: /media/hnvcam/AI/LLAMA_Models/Inkling-2-Mini-UD-Q4_K_XL.gguf (+ mmproj-Inkling-2-Mini-F16.gguf)
Local API: http://127.0.0.1:1235/v1
Set INKLING_PORT to override the port. Stop with Ctrl+C.
HELP
    exit 0
fi
if (( $# )); then
    printf 'Unknown argument: %s\n' "$1" >&2
    exit 2
fi

cd "$POLYSTRATA_ROOT"
exec "$POLYSTRATA_ROOT/.venv/bin/python" "$POLYSTRATA_ROOT/serve/server.py" \
    --engine strata \
    --config "$POLYSTRATA_ROOT/strata-inkling-ud-q4_k_xl.json" \
    --host 127.0.0.1 \
    --port "${INKLING_PORT:-1235}"
