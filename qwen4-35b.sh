#!/bin/bash
# Qwen4-35B-A3B on Basalt — DEFAULT launcher, DUAL-GPU: RTX 5070 Ti (main) + RTX 4060 (peer).
#
#   Measured 2026-12-10 on this machine (pack below): two 175k-context chats decoding
#   together = ~184-247 tok/s aggregate, zero expert stalls; one card managed 122 there.
#
#   Same pack, port and model flags as qwen4-35b-single.sh; the difference is three flags:
#     --gpu 0,1 --gpu-mode peer
#             The 5070 Ti runs the whole stack (dense, attention, KV, DFlash2, vision).
#             The 4060 (sm_89, PCIe 3.0 x4, 8 GB) becomes an expert peer: it holds whole
#             experts (complete up+down pairs, per-layer blocks) in what its VRAM has left
#             — about 7.5 GiB, roughly 2,200 of the 10,240 pairs — and computes their rows
#             locally, so those experts never stream from RAM. No layer pipeline runs on
#             the 4060: it cannot pace a window the way a layer split would.
#     --peer-reserve-mib 128
#             The documented floor (default 600): fills the 4060 with experts instead of
#             headroom. It is headless with nothing else on it. If start prints
#             "prefill peer: the peer's buffers do not fit", raise this (256/384).
#
#   Full LAYERS on the 4060 are not possible: basalt's split mode (a block of whole layers
#   per card) needs Blackwell sm_120 on every card; sm_89 is allowed only as an expert peer,
#   and only in a -DPEER_ADA=ON build. bin/basalt was rebuilt 2026-12-10 with PEER_ADA=ON
#   for this script; the previous binary is kept as bin/basalt.pre-peer-ada (rollback:
#   stop any server, then mv bin/basalt.pre-peer-ada bin/basalt).
#
#   STOP the single-GPU server first: both want GPU 0 and port 1234.
#   DFlash2 keeps drafting beside a peer (only a layer split refuses it).
#   Expect at start: "peer GPU 1: N experts". Peer mode is not measured on this model in
#   basalt's docs had not measured it — the run above is the first. If it is slower,
#   stop and run qwen4-35b-single.sh again (the new binary's one-card path is unchanged).
#
# Needs free system RAM for the experts that fit neither card (same as the one-GPU script).

cd ~/Workplace/basalt || exit 1

./bin/basalt serve /home/hnvcam/Workplace/basalt-data/qwen4-35b/Qwen4-35B-A3B-UD-Q6_K_XL.basalt \
  --gpu 0,1 \
  --gpu-mode peer \
  --peer-reserve-mib 128 \
  --port 1234 \
  --kv int8 \
  --max-context 262144 \
  --drafter dflash2 \
  --max-running 2 \
  --vision dynamic

cd ~/Workplace/llama-cli