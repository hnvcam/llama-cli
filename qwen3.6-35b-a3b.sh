!/bin/bash
# # Use Strata's single Qwen3.6 profile for both API clients and web chat.
# set -euo pipefail
# LLAMA_CLI_ROOT=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
# exec "$LLAMA_CLI_ROOT/../Strata/run-qwen36-ud-q4_k_xl.sh"

set -m   # turn on job control, even in a non-interactive script

cd ~/Workplace/llama.cpp/build/bin/

./llama-server -m /media/hnvcam/AI/LLAMA_Models/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf \
  -ngl 99 \
  -dev CUDA0,CUDA1 \
  -ts 1,0 \
  -c 131072 \
  -ub 2048 \
  -np 1 \
  -kvu \
  -b 2048 \
  -ctk q8_0 \
  -ctv q8_0 \
  --spec-type draft-mtp \
  --spec-draft-n-max 3 \
  -ot 'blk\.(19|20|21|22|23|24|25|26|27|28|29|30|31|32)\.(ffn_down_exps\.weight|ffn_gate_exps\.weight|ffn_up_exps\.weight)$=CUDA1,blk\.(33|34|35|36|37|38|39|40)\.(ffn_down_exps\.weight|ffn_gate_exps\.weight|ffn_up_exps\.weight)$=CPU,^token_embd\.weight$=CPU' \
  -fa on \
  --temp 1.0 --top-p 0.95 --top-k 20 \
  --port 1234


cd ~/Workplace/llama-cli