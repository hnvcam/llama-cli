#!/usr/bin/env bash
# Qwen4-35B-A3B UD-Q3_K_XL on the RTX 4060 via PolyStrata: 64k context, Q8_0 KV,
# CPU vision, embedded MTP. Both GGUF shards must be fully downloaded first.
set -euo pipefail
set -m

POLYSTRATA_ROOT='/home/hnvcam/Workplace/PolyStrata/terminal'

if [[ "${1:-}" == '--help' || "${1:-}" == '-h' ]]; then
    cat <<'HELP'
Usage: qwen4-35b-q3.sh
Starts Qwen4-35B-A3B UD-Q3_K_XL on the RTX 4060 with PolyStrata's strata-poly engine.
Settings: ~/Workplace/PolyStrata/terminal/strata-qwen4-35b.json
  64k context, Q8_0 KV cache, GPU 1 (RTX 4060) only, CPU vision
  (mmproj from the UD-Q6_K_XL folder), embedded MTP drafting.
Model: /media/hnvcam/AI/LLAMA_Models/UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf
       (+ shard 00002-of-00002 in the same folder, mapped automatically)
Local API: http://127.0.0.1:1235/v1
Set QWEN4_PORT to override the port. Stop with Ctrl+C.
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
    --config "$POLYSTRATA_ROOT/strata-qwen4-35b.json" \
    --host 127.0.0.1 \
    --port "${QWEN4_PORT:-1235}"