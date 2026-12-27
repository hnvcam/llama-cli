#!/bin/bash
# Qwen4-35B-A3B on Basalt, dual-GPU with one concurrent slot (np=1).
# Same settings as qwen4-35b.sh, with --max-running 1 instead of 2.
# RTX 5070 Ti (GPU 0) runs the main stack; RTX 4060 (GPU 1) is an expert peer.
# Unlike qwen4-35b-single.sh, this uses both cards.
# Stop any other server using these GPUs or port 1234 before starting.

cd ~/Workplace/basalt || exit 1

./bin/basalt serve /home/hnvcam/Workplace/basalt-data/qwen4-35b/Qwen4-35B-A3B-UD-Q6_K_XL.basalt \
  --gpu 0,1 \
  --gpu-mode peer \
  --peer-reserve-mib 128 \
  --port 1234 \
  --kv int8 \
  --max-context 262144 \
  --drafter dflash2 \
  --max-running 1 \
  --vision dynamic

cd ~/Workplace/llama-cli
