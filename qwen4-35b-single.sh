#!/bin/bash
# Qwen4-35B-A3B on Basalt (Blackwell engine), converted from the Unsloth UD-Q6_K_XL GGUFs.
#
#   pack:     ~/Workplace/basalt-data/qwen4-35b/Qwen4-35B-A3B-UD-Q6_K_XL.basalt
#             (basalt's convert.py --gguf ... --mmproj ... --compat-bf16, DFlash2 drafter attached;
#              on the root disk because /media/hnvcam/AI has only ~34G free)
#   drafter:  DFlash2 source kept at ~/Workplace/basalt-data/qwen4-35b/dflash2/ (already baked
#             into the pack; only needed to re-attach or roll back)
#   GPU:      --gpu 0 pins the RTX 5070 Ti; --max-running 1 = a single slot at a time.
#             (The 4060 can join as an expert peer — that is the default qwen4-35b.sh.)
#   context:  256k, int8 KV cache (--kv int8)
#   drafter:  DFlash 2 (the engine's default on one card), spec 8 tokens/window
#   vision:   dynamic (images borrow expert-cache slots)
#
# Single slot also halves the KV reservation (~2.9 GiB freed), so more experts stay resident.
# Needs free system RAM for the experts that do not fit in 16 GB of VRAM.

cd ~/Workplace/basalt || exit 1

./bin/basalt serve /home/hnvcam/Workplace/basalt-data/qwen4-35b/Qwen4-35B-A3B-UD-Q6_K_XL.basalt \
  --gpu 0 \
  --port 1234 \
  --kv int8 \
  --max-context 262144 \
  --drafter dflash2 \
  --max-running 1 \
  --vision dynamic

cd ~/Workplace/llama-cli