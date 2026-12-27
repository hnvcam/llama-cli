#!/bin/bash
# Mistral 5 Nano Preview ("NemoChonk-Nano-95B-A7B") on Basalt — DUAL-GPU: RTX 5070 Ti (main) + RTX 4060 (peer).
#
#   95B parameters, ~7B active, MXFP4 experts, 1M context, vision (pack: 55.15 GiB).
#   Same shape as qwen4-35b.sh:
#     --gpu 0,1 --gpu-mode peer
#             The 5070 Ti runs the whole stack (DeltaProduct mixers, sparse attention, KV,
#             the MTP drafter, vision). The 4060 (sm_89) becomes an expert peer: it holds
#             whole experts and computes their rows locally (this build compiles mistral5's
#             peer kernels for sm_89 — PEER_ADA=ON). A layer split is not available: sm_89
#             is allowed only as an expert peer.
#     --peer-reserve-mib 128
#             The documented floor: fills the 4060 with experts instead of headroom (it is
#             headless with nothing else on it). If start prints "prefill peer: the peer's
#             buffers do not fit", raise this (256/384).
#     --spec 4
#             The release's MTP drafter, the default: anchor + three drafts in one window.
#             Below 2 the drafter is off and not loaded (--spec 0).
#     --kv int8 --max-context 262144 --max-running 2 --vision dynamic
#             Same as qwen4-35b.sh. The KV pool is small (~6.4 KB a position: 1.6 GiB at
#             262144); mistral5 accepts up to 1048576 if you want it.
#
#   Watch — the docs measure mistral5 with the peer on PCIe 5.0 x8 (+7% conversation decode)
#   and a community run with PCIe 4.0 x4 (17% SLOWER than the main card alone); this 4060 is
#   PCIe 3.0 x4. The peer buys expert capacity, not decode speed: if it is slower than one
#   card, drop to --gpu 0 and remove --gpu-mode and --peer-reserve-mib (the 5070 Ti then
#   streams experts from RAM).
#
#   STOP the qwen4 server first: both want GPU 0 and port 1234, and the expert tier wants
#   the system RAM the qwen4 server holds (~39 GiB). Expect at start: "peer GPU 1: N
#   experts" and the RAM expert tier line.
#   Needs bin/basalt built with mistral5 registered:
#     cmake -S . -B build -DBASALT_MODELS="qwen4exp;mistral5"   (PEER_ADA=ON stays in the cache)

cd ~/Workplace/basalt || exit 1

./bin/basalt serve /media/hnvcam/AI/LLAMA_Models/Mistral-5-Nano-Preview-MXFP4.basalt \
  --gpu 0,1 \
  --gpu-mode peer \
  --peer-reserve-mib 128 \
  --port 1234 \
  --kv int8 \
  --max-context 262144 \
  --spec 4 \
  --max-running 2 \
  --vision dynamic

cd ~/Workplace/llama-cli