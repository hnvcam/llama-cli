#!/usr/bin/env bash
# Ornith 1.5 35B Q4_K_M: 64k context, CPU vision, local model files.
set -euo pipefail
set -m

POLYSTRATA_ROOT='/home/hnvcam/Workplace/PolyStrata/terminal'

cd "$POLYSTRATA_ROOT"
exec "$POLYSTRATA_ROOT/.venv/bin/python" "$POLYSTRATA_ROOT/serve/server.py" \
    --engine strata \
    --config "$POLYSTRATA_ROOT/strata-ornith-1.5-q4_k_m.json" \
    --host 127.0.0.1 \
    --port 1235
