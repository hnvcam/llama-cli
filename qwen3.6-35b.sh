#!/usr/bin/env bash
# Qwen3.6-35B-A3B UD-Q4_K_M: existing RTX 4060 profile, 64k context.
set -euo pipefail
set -m

POLYSTRATA_ROOT='/home/hnvcam/Workplace/PolyStrata/terminal'

cd "$POLYSTRATA_ROOT"
exec "$POLYSTRATA_ROOT/.venv/bin/python" "$POLYSTRATA_ROOT/serve/server.py" \
    --engine strata \
    --config "$POLYSTRATA_ROOT/strata-qwen36-ud-q4_k_m.json" \
    --host 127.0.0.1 \
    --port 1235
