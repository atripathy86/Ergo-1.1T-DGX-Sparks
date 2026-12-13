# Changelog

## Unreleased

- Initial TP=4 DGX Spark recipe for `Amazon-FMR/Ergo-1.1T-EXL3-2.5bpw` on upstream TensorFold (`bf1a2eb2`).
- Added native CUDA `ergo` family (`0001-ergo-cuda-tp4-exl3-fp8-kv.patch`):
  - EXL3 `mcg` 2-proj EP=4 routed experts (`shared_in=1` single rotation, BF16 expert outputs)
  - 64-member tiled EXL3 prompt kernels (`ergo_exl3_prompt_up_k{4,6,8}`, `ergo_exl3_prompt_down_k{4,6,8}_bf16`) with `MAX_ROWS=2048` (`LOCAL_RING=4096`)
  - Per-row INT8 (`Q8`) dense projections + `lm_head` with vectorized decode GEMV and Q8 → BF16 cuBLASLt TensorCore prefill GEMM
  - BF16 TP=4 collectives (`@activation=bf16`) over 4-rank dual-HCA RoCE v2 (`-Dtp-nvcc`, `TF_TP_ROCE_FAST=1`, `TF_TP_ROCE_CPU=19`, `TF_TP_PLAN_PIN=auto`)
  - FP8 E4M3 KV cache (48 local 512-token sliding-window rings + 16 global full-causal layers)
- Added Ergo `<ctrl1>`/`<ctrl2>` reasoning split and `<ctrl3>`/`<ctrl4>` OpenAI `tool_calls` parsing (`0084-ergo-server-reply-markers.patch`).
- Added safe special-only fallback for Ergo's normalized added tokens (`\n`, `\n\n`, `▁▁`, HTML tags) (`0085-ergo-tokenizer-normalized-mask.patch`).
- Integrated `tensorfold-recipe-extras` (`0083-server-extra-eos-and-tool-reject-log.patch`, `TENSORFOLD_PREFILL_SHARE=0.68`, `TF_EXTRA_EOS=<ctrl100>`, `scripts/memavail.sh`).
