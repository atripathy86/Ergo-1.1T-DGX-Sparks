<h1 align="center">Ergo-1.1T on NVIDIA DGX Sparks with TensorFold</h1>

<p align="center">
  <img src=".github/image.webp" alt="Ergo-1.1T on NVIDIA DGX Sparks with TensorFold" width="100%" />
</p>

<p align="center">
  <sub>by <a href="https://x.com/MiaAI_lab">Mia's AI Lab</a></sub>
  <br><br>
  <a href="https://github.com/sponsors/MiaAI-Lab" target="_blank" rel="noopener noreferrer" style="display:inline-block;margin:0 8px;vertical-align:middle;"><img src="https://img.shields.io/badge/Sponsor%20me%20on%20GitHub-181717?style=for-the-badge&logo=githubsponsors&logoColor=white" alt="Sponsor me on GitHub" height="28" style="height:28px;width:auto;vertical-align:middle;border:0;" /></a>
  <a href="https://x.com/MiaAI_lab" target="_blank" rel="noopener noreferrer" style="display:inline-block;margin:0 8px;vertical-align:middle;"><img src="https://img.shields.io/badge/Follow%20me%20on%20X-000000?style=for-the-badge&logo=x&logoColor=white" alt="Follow Mia on X" height="28" style="height:28px;width:auto;vertical-align:middle;border:0;" /></a>
</p>

Serves **[Mia-AiLab/Ergo-1.1T-EXL3-v2-2.5bpw](https://huggingface.co/Mia-AiLab/Ergo-1.1T-EXL3-v2-2.5bpw)** (`mul1` codebook, `2.5 bpw` MoE experts, `Q8` dense projections) across four NVIDIA DGX Sparks (`spark1`..`spark4`) over switched dual-HCA ConnectX-7 RoCE v2 (`./start.sh`) or switchless QSFP ring / LAN (`./start-switchless.sh`) at `TP=4`, loading weights from `spark1` over NFS to `spark2`..`spark4`.

Out of the box, this recipe comes configured with **512K context (`CONTEXT=524288`)** and **4 concurrent streams (`PARALLEL=4`)** by default (**2.0M total KV tokens**):
- **Context & Concurrency:** `CONTEXT=524288` (**512K per slot**) × `PARALLEL=4` (**4 concurrent streams**, **2.0M total KV tokens**); or `PARALLEL=2 CONTEXT=1048576` for a **1M-token** window in the same KV budget
- **Target KV Cache:** **5-bit Hadamard-rotated KV (`TF_ERGO_KV5=1`, `11.29 GiB/rank`)** — 33% smaller than FP8 KV with zero quality regression
- **Speculative Decoding:** Full 5-layer Q8 **`Ergo-dspark`** with **64K Hadamard-rotated INT8 (`rotS8`) KV** (`0.69 GiB/rank`) and `K ∈ {3, 4, 6, 8}` adaptive drafting
- **Memory Headroom:** `7.00–8.95 GiB` `MemAvailable` on every Spark (`121 GiB` unified memory/node)
- **Quant Compatibility:** Runs both `2.5bpw-mul1` (`K2=5`) and `3bpw-mul1` (`K2=6`) with the same image; legacy `mcg` quants remain supported via `--mcg` or `ERGO_MCG=1`

---

## Official Benchmarks (4× DGX Spark GB10, TP=4, RoCE v2, SparkDash)

Measured live with **SparkDash** on the default release configuration (`Ergo-1.1T-EXL3-2.5bpw-mul1`, Q5 Hadamard KV, `Ergo-dspark` on, `512K × 4`).

### Decode Throughput — Prose (`temp=1.0` · `thinking=on` · `top_k=20`)

| Concurrency | Aggregate tok/s | Per-Stream tok/s | TTFT |
|---:|---:|---:|---:|
| **×1** | **34.6 tok/s** | 34.6 tok/s | 325 ms |
| **×2** | **50.7 tok/s** | 26.5 tok/s | 496 ms |
| **×3** | **60.5 tok/s** | 21.2 tok/s | 670 ms |
| **×4** | **65.6 tok/s** | 17.4 tok/s | 830 ms |

### Prefill Throughput (`4K` → `256K`)

| Context Length | Prompt Tokens | Prefill Speed | TTFT |
|---:|---:|---:|---:|
| **4K** | 4,173 | **2,033.5 tok/s** | 2.40 s |
| **8K** | 8,267 | **1,991.9 tok/s** | 4.49 s |
| **32K** | 32,845 | **1,886.9 tok/s** | 17.75 s |
| **64K** | 65,613 | **1,767.5 tok/s** | 37.47 s |
| **128K** | 131,148 | **1,571.5 tok/s** | 83.80 s |
| **256K** | 262,220 | **1,284.8 tok/s** | 204.44 s |

### Memory Footprint (per DGX Spark GB10, 121 GiB Unified RAM)

| Component | Per-Rank Footprint |
|---|---:|
| Model weights (`dense=q8`, `moe=tp4-hstripe`, `2.5bpw-mul1`) | `86.36 GiB` (`86.75 GiB` reserved) |
| Target Q5 Hadamard KV cache (`512K × 4 slots`) | `11.29 GiB` (`2.82 GiB/slot`) |
| `Ergo-dspark` drafter (5L Q8 + LM Q4 + `64K rotS8` KV) | `1.96 GiB` (incl. `0.69 GiB` KV) |
| **Host `MemAvailable` post-load (`spark1`..`spark4`)** | **`7.00–8.95 GiB`** |

> **1M-token single-session window:** Because Ergo's KV cache is statically allocated per slot (`slots × context`), `PARALLEL=4 × 512K` (`2.0M` total KV tokens) is the maximum power-of-two window at 4-way concurrency. To run a **1M-token context** in the exact same `11.29 GiB/rank` KV budget, start with `PARALLEL=2 CONTEXT=1048576 ./start.sh`.

---

## Quality Validation: 5-bit Hadamard KV (`TF_ERGO_KV5=1`) vs FP8 KV (`TF_ERGO_KV5=0`)

Deterministic (`temperature=0.0`, `reasoning_effort="none"`) 19-prompt evaluation on the exact same `Ergo-1.1T-EXL3-2.5bpw-mul1` weights at `512K` context confirmed **zero quality regression** from Q5 Hadamard KV while cutting KV cache memory by **33%**:

| Benchmark | Q5 Hadamard KV (`TF_ERGO_KV5=1`, default) | FP8 KV (`TF_ERGO_KV5=0`) |
|---|---|---|
| Single-Needle NIAH (`4K / 16K / 32K / 73K`, early/mid/late) | **10/10 found** (7 codes + 3 `"Do not share"` refusals) | **10/10 found** (same 7/3 split) |
| Multi-Needle Synthesis (`16K`, 3 needles summed: `147+285+319=751`) | **PASS** (bit-for-bit identical to FP8) | **PASS** |
| Math / Logic / Code / SQL / CS QA (8 prompts) | **8/8 (100%)** | **7/8 (87.5%)** (`logic_order` wrong) |
| Bit-for-bit identical long-context outputs | **9/11** long-context prompts (incl. both 73K prompts & 16K sum) | — |
| KV Cache per 512K slot (`TP=4`) | **2.82 GiB/rank** (`11.29 GiB` @ `PARALLEL=4`) | **4.24 GiB/rank** (`8.47 GiB` @ `PARALLEL=2`) |
| `73K`-token NIAH end-to-end latency | **46.5 s** | **47.0 s** |

---

## Architecture & Patch Stack

Upstream [TensorFold](https://github.com/ashhart/TensorFold) (`bf1a2eb2`) includes Ergo support only in its Metal (`engines/mlx_tf`) and Vulkan (`engines/vulkan_tf`) backends. This recipe patches upstream TensorFold cleanly via `patches/engine/*.patch` (**38 base patches**) and `patches/engine-mul1/*.patch` (**17 `mul1` patches**, applied by default and skipped when opting into `--mcg` / `ERGO_MCG=1`):

- **Native Ergo CUDA Engine (`zig/src/families/ergo/` + `zig/kernels/cuda/`):**
  - 3:1 local/global attention (48 local 512-token sliding-window interleaved-RoPE layers + 16 global full-causal NoPE layers)
  - **5-bit Hadamard-rotated KV cache (`TF_ERGO_KV5=1`)** with hoisted `fwht128(Q)` inside `ergo_qk_norm_rope_kv_q5`, zero-spill FlashDecoding/verify attention, and opt-in FP8 KV (`TF_ERGO_KV5=0`)
  - FP32 gated spherical residual stream (`rms_norm_eps = 1e-12`) and BF16 TP=4 dual-HCA RoCE v2 collectives (`tp_roce_multi`, `TF_TP_ROCE_FAST=1`, `TF_TP_ROCE_RS=320`)
  - Per-row INT8 (`Q8`) dense projections + `lm_head` (`TF_ERGO_DENSE_Q8=1`) with streaming GEMV + 128B-coalesced `c128` TensorCore kernels for decode/verify and cuBLASLt TensorCore GEMM for prefill
- **`mul1` EXL3 MoE Kernels (`patches/engine-mul1/0001..0017`):**
  - Unified hidden-striped TP=4 EXL3 (`moe=tp4-hstripe`) supporting both **`K2=5` (`2.5 bpw`)** and **`K2=6` (`3.0 bpw`)** `mul1` experts
  - **Hybrid DP + Deterministic Stream-K `K2=5` MoE decode** (`rows=6..16`) with wave-gated DP bypass, eliminating GB10's 48-SM wave-quantization tail cliffs, plus deferred `shared_down` overlap across `AG(xd)`
  - High-throughput FP8-TC EXL3 prefill (`BM32/64/128`, `1,285–2,034 tok/s` from `256K` down to `4K`)
- **Speculative Decoding (`Ergo-dspark`):**
  - Full 5-layer Q8 drafter with fused `wgateup + SiLU`, Cauchy-Schwarz Markov pruning, **64K Hadamard-rotated INT8 (`rotS8`) KV** (physical ring-wrap verified past `76.5K` tokens), `K ∈ {3, 4, 6, 8}` adaptive depth, per-active-slot (`S=2,3,4`) online affine verify-cost learner, and exact in-graph distributed nucleus sampling (`dist_nuc_fast`)
- **Server & Tokenizer Integration:**
  - Ergo `<ctrl1>`/`<ctrl2>` reasoning split, `<ctrl3>`/`<ctrl4>` OpenAI `tool_calls` parsing, `TF_EXTRA_EOS=<ctrl100>`, `TENSORFOLD_PREFILL_SHARE=0.68`, and `scripts/memavail.sh`

---

## Quick Start (TP=4)

1. **Weights on `spark1` (auto-downloaded if missing) & NFS export:**
   - Default model: [`Mia-AiLab/Ergo-1.1T-EXL3-v2-2.5bpw`](https://huggingface.co/Mia-AiLab/Ergo-1.1T-EXL3-v2-2.5bpw) → `~/models/hf/Ergo-1.1T-EXL3-2.5bpw-mul1` (auto-downloaded by `./start.sh` / `./scripts/prepare.sh` when `AUTO_DOWNLOAD=1`)
   - Drafter: [`Amazon-FMR/Ergo-dspark`](https://huggingface.co/Amazon-FMR/Ergo-dspark) → `~/models/hf/Ergo-dspark` (also auto-downloaded when `AUTO_DOWNLOAD=1`)
   - Export both directories read-only from `spark1` over NFS to your ConnectX-7 subnet (or LAN/Tailscale subnet if running `./start-switchless.sh`; replace `/home/<user>` with your `$HOME`):
     ```bash
     # /etc/exports on spark1:
     /home/<user>/models/hf/Ergo-1.1T-EXL3-2.5bpw-mul1 10.80.0.0/24(ro,sync,no_subtree_check)
     /home/<user>/models/hf/Ergo-dspark                10.80.0.0/24(ro,sync,no_subtree_check)
     sudo exportfs -ra
     ```
2. **Optional local overrides:** copy `scripts/local.sh.example` to `scripts/local.sh` (gitignored).
   - **Switchless ring cabling:** if running without a switch (`./start-switchless.sh`), cable the four Sparks in a ring (`spark1` ↔ `spark2` ↔ `spark3` ↔ `spark4` ↔ `spark1`, one subnet per cable) and list `WORKER`, `WORKER2`, `WORKER3` in `scripts/local.sh` in ring order. `start-switchless.sh` auto-detects the ring, generates per-rank NCCL graphs, configures NCCL ring routing (`TF_COMM_BACKEND=nccl`, `TF_TP_PLAN_LINK=nccl`, `TF_TP_ROCE_RELAY=0`), and auto-detects `MASTER_ADDR` / `NFS_SERVER` from Tailscale or your LAN (falling back to LAN/TCP if no RDMA links are up).
3. **Build & distribute the Docker image** across `spark1`..`spark4` (or let `./start.sh` do it automatically):
   ```bash
   ./scripts/prepare.sh          # default: mul1 (2.5bpw & 3bpw)
   ./scripts/prepare.sh --mcg    # opt-in: legacy mcg quant
   ```
4. **Start the 4-Spark TP=4 server** (exposes OpenAI-compatible API on `http://<MASTER_ADDR>:8888/v1`, default `http://10.80.0.1:8888/v1`):
   ```bash
   ./start.sh                                      # default: mul1, Q5 KV, 512K × 4 (switched RoCE)
   ./start-switchless.sh                           # without a switch (auto-detects QSFP ring relay or LAN/TCP)
   PARALLEL=2 CONTEXT=1048576 ./start.sh           # 1M context × 2 slots
   TF_ERGO_KV5=0 ./start.sh                        # opt-in FP8 KV cache
   ./start.sh --mcg                                # opt-in legacy mcg quant
   ```
5. **Stop and archive logs:**
   ```bash
   ./stop.sh
   ```
6. **Check memory headroom & run recipe self-checks:**
   ```bash
   ./scripts/memavail.sh
   ./scripts/tests/run.sh
   ```

---

## Configuration

Override via environment variables, `.env`, or `scripts/local.sh` (defaults in [`scripts/config.sh`](scripts/config.sh)):

| Variable | Default | Meaning |
| --- | --- | --- |
| `CONTEXT` | `524288` | Context window per slot (**512K** by default; up to `1048576` with `PARALLEL=2`) |
| `PARALLEL` | `4` | Concurrent streams (**4** by default; `512K × 4 = 2.0M` total KV tokens) |
| `AUTO_DOWNLOAD` | `1` | Auto-download `HF_REPO` and `DSPARK_HF_REPO` if missing or incomplete (`0` disables) |
| `HF_REPO` | `Mia-AiLab/Ergo-1.1T-EXL3-v2-2.5bpw` | Hugging Face repo ID for auto-download (`mul1` default) |
| `DSPARK_HF_REPO` | `Amazon-FMR/Ergo-dspark` | Hugging Face repo ID for `Ergo-dspark` drafter auto-download |
| `MODEL_DIR` | `$HOME/models/hf/Ergo-1.1T-EXL3-2.5bpw-mul1` | Local checkpoint path on `spark1` (exported over NFS to `spark2`..`spark4`) |
| `DSPARK_DIR` | `$HOME/models/hf/Ergo-dspark` | Local `Ergo-dspark` speculative drafter path on `spark1` (exported over NFS to `spark2`..`spark4`) |
| `TF_ERGO_KV5` | `1` | 5-bit Hadamard-rotated KV cache (`1` by default for `mul1`; `0` for FP8 KV) |
| `ERGO_MCG` | `0` | Legacy `mcg` codebook opt-in (`--mcg` or `ERGO_MCG=1`) |
| `WORKER` / `WORKER2` / `WORKER3` | `spark2` / `spark3` / `spark4` | SSH targets for ranks 1..3 |
| `MASTER_ADDR` / `NFS_SERVER` | `10.80.0.1` | Head Spark (`spark1`) ConnectX-7 IPv4 address for TP=4 master & NFS |
| `SOCKET_IFNAME` / `NCCL_IB_HCA` | `enp1s0f1np1` / `rocep1s0f1,roceP2p1s0f1` | ConnectX-7 network interface & RDMA HCAs (use `f0` names if cabled on port 0) |
| `PORT` / `HOST` | `8888` / `0.0.0.0` | OpenAI-compatible API listen port / address on `spark1` |

---

## Repository Structure

- `docker/Dockerfile` — builds patched TensorFold (`sm_121`, `-Dtp-nvcc` for 4-rank RoCE, Zig 0.17.0, CUDA 13.3, xgrammar, rdma-core)
- `patches/engine/` — 38 ordered base git patches applied to pinned upstream `TF_REF` (used directly for opt-in `--mcg`)
- `patches/engine-mul1/` — 17 `mul1`-specific patches (`0001..0017`) applied on top of `patches/engine/` by default
- `scripts/` — `banner.sh`, `config.sh`, `nodes.sh`, `prepare.sh`, `switchless.sh`, `memavail.sh`, `local.sh.example`, `tests/run.sh`
- `templates/ergo.jinja` — official Ergo chat template (`<ctrl1>..<ctrl4>` thinking & tool calling)
- `start.sh` / `start-switchless.sh` / `stop.sh` — TP=4 cluster lifecycle (switched ConnectX-7 RoCE v2 or switchless QSFP ring / LAN) + NFS

---

## Credits

### MiaAI-Lab

All engine patches (`patches/engine/` and `patches/engine-mul1/`), TP=4 cluster orchestration scripts (`start.sh`, `start-switchless.sh`, `stop.sh`, `scripts/`), and the [`Mia-AiLab/Ergo-1.1T-EXL3-v2-2.5bpw`](https://huggingface.co/Mia-AiLab/Ergo-1.1T-EXL3-v2-2.5bpw) quantization were developed by **[MiaAI-Lab](https://github.com/MiaAI-Lab)**:

- **Native Ergo CUDA TP=4 Engine (`patches/engine/`, 38 patches)**: Native Zig + CUDA Ergo family (`3:1` local sliding-window / global NoPE attention), 5-bit Hadamard-rotated KV cache (`TF_ERGO_KV5=1`), per-row Q8 dense projections + `lm_head`, `Ergo-dspark` 5-layer Q8 drafter with 64K `rotS8` KV and adaptive depth, and dual-HCA ConnectX-7 RoCE v2 collectives.
- **`mul1` EXL3 MoE & Decode/Prefill Optimizations (`patches/engine-mul1/`, 17 patches)**: Unified hidden-striped TP=4 EXL3 (`K2=5` `2.5 bpw` and `K2=6` `3.0 bpw` `mul1`), hybrid DP + Stream-K decode, FP8-TC EXL3 prefill, and `C1` draft/verify optimizations.
- **Benchmarking**: Throughput and latency measurements were collected with **[sparkDash](https://github.com/MiaAI-Lab/sparkDash/)**.

### Upstream Projects & Acknowledgements

- **[TensorFold](https://github.com/ashhart/TensorFold)** ([ashhart](https://github.com/ashhart) & contributors) — native Zig + CUDA inference engine (`tensorfold-native`, base commit `bf1a2eb229fc`), RoCE v2 transport, and OpenAI/Anthropic-compatible HTTP server.
- **[ExLlamaV3](https://github.com/turboderp-org/exllamav3)** ([turboderp](https://github.com/turboderp) & contributors) — EXL3 quantization format and `mul1` / `mcg` codebooks.
- **[XGrammar](https://github.com/mlc-ai/xgrammar)** (`v0.2.8`, Apache-2.0, [MLC AI](https://github.com/mlc-ai)) — constrained structured-output and grammar-guided decoding.
- **[Zig](https://ziglang.org/)** (`0.17.0`, Zig Software Foundation & contributors) — compiler and build system for `tensorfold-native` and embedded CUDA fatbins.
- **NVIDIA** — DGX Spark (GB10 `sm_121`), CUDA Toolkit (`13.3.1`), NCCL, ConnectX-7 RoCE v2, and `rdma-core`.
- **Amazon-FMR/Ergo** — base model architecture and `templates/ergo.jinja` chat template.
- **[tensorfold-recipe-extras](https://github.com/MiaAI-Lab/tensorfold-recipe-extras)** & **[GLM-5.3-Flash-DGX-Sparks-1104](https://github.com/MiaAI-Lab/GLM-5.3-Flash-DGX-Sparks-1104)** — recipe structure and prefill/EOS helpers.
- **[Hugging Face](https://huggingface.co/)** — model hosting and `huggingface_hub` / `hf` CLI for automatic checkpoint downloads.

---

## License & Notices

This repository is licensed under the **[Apache License 2.0](LICENSE)**. See [NOTICE.md](NOTICE.md) for third-party notices and acknowledgements.
