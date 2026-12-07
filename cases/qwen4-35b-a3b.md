# Qwen4-35B-A3B

Measured on December 6, 2026 on one RTX 3090 (Ampere `sm_86`, 24 GB VRAM, 300 W, CUDA 12.8) and two RTX 3090 cards for multi-card continuous batching. Architecture: 35B total (~3B active), 40 MoE layers x 256 routed experts (10,240 experts total, top-8 + 1 shared expert), 30 Gated DeltaNet (GDN) linear-attention layers + 10 QSA sparse-attention layers, 4-stream hyper-connections (HC), 248,320 vocabulary, 11 GB PLE n-gram table, native MTP head, optional 213 MiB DFlash 2 drafter, and CPU vision (`mmproj-F16`).

Tags: `#in-vram #1gpu #prefill #decode #quant #kernel #drafter #kv #batch #long-context #quality-risk`

Two engines were tuned on the same model and hardware:

1. **Strata** (`alesha-pro/Strata`, commit `6328e2f1e`): production solo + continuous batching + 256K INT8 KV + DFlash 2 + CPU vision (`0 MiB` VRAM).
2. **Project Maya (`qwen4moe`)** (`mw00/project-maya`, PR `#1579`, merged): clean-room Ampere (`sm_86`) prefill and decode pass from `main` (`2d09df1a`), plus a separate experimental `dp4a` / broad-Q8 decode branch (`sm86/decode-v2-dp4a-moe`, kept out of `main`).

## Quants and memory floor (1x RTX 3090, 936.1 GB/s peak)

| Quant | Size | Eval PPL (5-seg) | Dense + 8 active experts / tok | Bandwidth floor (T=1) | Notes |
|---|---:|---:|---:|---:|---|
| `UD-Q4_K_XL` | 23.0 GB | 8.538 | | | Leaves almost no headroom for deep KV + drafter on 1 card |
| `UD-IQ4_XS` | ~20 GB | | 1.964 + 0.545 = 2.509 GB | 2.68 ms (calc) | Routed gate/up `IQ4_XS`, down `Q4_K`; GDN QKV `Q5_K` |
| `GSQ-RCO-IQ3_XXS` | 14.03 GB | 8.369 | 1.720 + 0.378 = 2.098 GB | 2.24 ms (calc) | Non-uniform mix: 39/40 layers signed `IQ2/IQ3` down (`1 IQ2_XXS, 1 IQ2_XS, 4 IQ2_S, 4 IQ3_XXS, 30 IQ3_S`), 1 layer `IQ1_M` gate/up; leaves ~9 GB on 1 card for 256K INT8 KV + DFlash 2 + batching |

## Strata: native IQ2/IQ3 prefill down kernels + single-card full stack

| Experiment | Result | Pointer |
|---|---|---|
| Non-uniform `GSQ-RCO-IQ3_XXS` (14.03 GB) vs `UD-Q4_K_XL` (23.0 GB) | Better PPL (`8.369` vs `8.538`) and ~9 GB free for 256K INT8 KV + 213 MiB DFlash 2 + CPU vision (`0.59 s`, `0 MiB` VRAM). Single-stream decode: 265 prose, 298 code, 409 JSON, 981 JSON edit, 1,004 tok/s agentic edit (264-952 at 256K). Continuous batching: 506 tok/s (16 slots, INT8 KV) / 550 tok/s (24 slots) on 1 card; 1,026 tok/s on 2 cards (1,072 on `UD-IQ4_XS`) | [Quants](../playbook/09-quants.md), [Speculation](../playbook/08-speculative-decoding.md) |
| 5 fused INT8 TC prefill down kernels (`IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S`) + chunk `1024` | Fuses 39/40 layers (dequant time at 2K dropped `502 -> 23 ms`). Isolated 256K full stack: `pp2048` `1,497 -> 2,992`, `pp8192` `1,857 -> 4,594`, `pp16384` `1,923 -> 4,815 tok/s`, full 261,632-token prompt `3,447 tok/s` (`4,786 MiB` free). Live service (`--prefill 1024`): `pp2048` `1,630 -> 4,069 tok/s`, `pp8192` `2,248 -> 5,021 tok/s`. Kernel cosine `1.000000000000` (rel L2 `~8e-8`), 66/66 greedy match. Tradeoff: fixed-continuation edit decode dipped `-4.4%` (`729 -> 698 tok/s`, 242/302 vs 244/298 DFlash 2 acceptance; code `+1.8%`, prose `-0.2%`) | [Prefill](../playbook/07-prefill.md), [Quality](../playbook/15-quality-and-release-gates.md) |
| `cp.async`-staged down loads inside fused `IQ3_S` TC prefill (128-row tile) | Rejected: direct loads `2.128 / 2.245 ms` vs staged `2.063 / 2.289 ms` at 512 / 1,024 tokens. Kept direct loads and 64-row production tile (`78,080 B` max SMEM on `IQ2_S`) | [Prefill](../playbook/07-prefill.md) |

## Project Maya (`qwen4moe`, PR #1579): clean-room Ampere prefill and decode

Cold prefill (`1x RTX 3090`, 300 W, `--kv q8`, `--prefill-chunk 2048`, `-n 0`):

| Model | Prompt | `main` (`2d09df1a`) | PR `#1579` | Speedup |
|---|---:|---:|---:|---:|
| `UD-IQ4_XS` | `pp2048` | `1,201.1 ms` (`1,705 tok/s`) | `589.8 ms` (`3,472 tok/s`) | `2.04x` |
| `UD-IQ4_XS` | `pp8192` | `5,610.2 ms` (`1,460 tok/s`) | `2,486.9 ms` (`3,294 tok/s`) | `2.26x` |
| `GSQ-RCO-IQ3_XXS` | `pp2048` | `1,132.9 ms` (`1,808 tok/s`) | `630.1 ms` (`3,250 tok/s`) | `1.80x` |
| `GSQ-RCO-IQ3_XXS` | `pp8192` | `5,352.0 ms` (`1,531 tok/s`) | `2,624.6 ms` (`3,121 tok/s`) | `2.04x` |

`Q4_PROF=1` breakdown (`UD-IQ4_XS`, `pp2048`, total device time `1,189.3 -> 579.1 ms`, `2.05x`):

- **Grouped MoE prefill (`PF-24`):** double-buffered `cp.async` + `ldmatrix` + `mma.sync.aligned.m16n8k16`, SMEM LUT cache with `__popc` sign parity, hybrid `BM=64/128` across 13 quant formats. `gemm_group` `546.4 -> 137.3 ms` (**3.98x**; `1,879 -> 452 ms` at 8K), `GSQ` `470.5 -> 153.3 ms` (**3.07x**), `KL = 0` (35/35 GPU quant parity checks).
- **Dense FP22 GEMM + 4-stream HC (`PF-27`):** 512-thread split-precision FP22 `cp.async` + `ldmatrix` + `mma.sync` with L2 output-block grouping + fused 4-stream HC gates and streamed narrow HC down conversion. `gemm` `330.2 -> 257.1 ms` (`1,321 -> 1,000 ms` at 8K), `hc_mix + hc_comb` `63.3 -> 38.9 ms`, `KL = 0`.
- **GDN + QSA indexer + sparse attention (`PF-26`):** chunked `C=64` WY parallel GDN (`118.7 -> 64.1 ms` at 2K; `417.5 -> 213.6 ms` at 8K), parallel `qsa_pool` (`20.6 -> 0.47 ms`, **44x**), `mma.sync` indexer + SMEM radix top-k `qsa_select` (`26.1 -> 0.21 ms`, **127x** at 2K; `142.9 -> 6.07 ms` at 8K), single-sync `mma.sync` sparse union-of-pools attention (`attn` at 8K `749.5 -> 192.3 ms`, **3.90x**).

Decode (`--serve`, CUDA Graphs ON, 200 greedy tokens, `1x RTX 3090`, `--kv q8`):

| Model | Mode | `main` (`2d09df1a`) | PR `#1579` |
|---|---|---:|---:|
| `UD-IQ4_XS` | `short24`, `off` | `70.1 tok/s` | `112.8 tok/s` |
| `UD-IQ4_XS` | `p2048`, `off` | `68.6 tok/s` | `108.0 tok/s` |
| `UD-IQ4_XS` | `p2048`, `mtp` | `70.1 tok/s` | `154.3 tok/s` |
| `UD-IQ4_XS` | `p2048`, `on` (`mtp+lookup`) | `63.7 tok/s` | `176.0 tok/s` |
| `GSQ-RCO-IQ3_XXS` | `short24`, `off` | `92.5 tok/s` | `119.8 tok/s` |
| `GSQ-RCO-IQ3_XXS` | `p2048`, `off` | `89.8 tok/s` | `114.9 tok/s` |
| `GSQ-RCO-IQ3_XXS` | `p2048`, `mtp` | `92.1 tok/s` | `175.0 tok/s` |
| `GSQ-RCO-IQ3_XXS` | `p2048`, `on` (`mtp+lookup`) | `96.5 tok/s` | `220.1 tok/s` |

Decode gains came from fast `sm_86` routed gate/up (`3.52 -> 1.21 ms/tok`), GDN `gemv` (`6.64 -> 4.32 ms/tok`), shared-weight paired verify columns (`T=2 / T=1` microbenchmark ratio `1.024-1.130x`), 128-thread register-resident `hc_mix_rank256`, 1-warp zero-barrier router shuffle, warp `attn_prep_fast`, and 16-token split-K `attn_fast` (`PL-25`). Fixing speculative verify parity (`SD-19`) eliminated a divergence present on stock `main` (tokens 28-152): all 12 `--serve` cases matched SHA-256 bit-for-bit across `off`, `mtp`, and `on` with `--parts-check` returning `largest difference 0` (`32/32` tokens).

## What did not ship (`sm86/decode-v2-dp4a-moe`, `QP-20`)

- **Default `dp4a` `moe_down` + paired GEMV (`a54c46f24717`):** raised plain `p2048` decode `+4.9%` on UD (`103.9 -> 109.0`) and `+2.8%` on GSQ (`112.4 -> 115.5`) while cutting `moe_down` by `-25%`, but regressed GSQ `p2048` `on` (`mtp+lookup`) by `-4.5%` (`213.1 -> 203.5 tok/s` at unchanged acceptance). Kept off `main`.
- **Broad single-plane Q8 decode (`MAYA_Q4_GPU_DECODE_Q8=1`):** lifted `p2048` plain/MTP (`115.3 / 120.5` UD, `123.5 / 163.7` GSQ), but added `0.10-0.19 ms/tok` activation-quant overhead and raised 2K 200-row mean KL vs FP32 repeatable to `0.18572` (UD) and `0.21729` (GSQ), failing the `< 0.01` 2K KL gate (short-24 KL stayed `0.00367` / `0.00333`, showing why short-prompt KL checks miss 2K GDN+QSA drift).

Engines: [Strata fork](https://github.com/alesha-pro/Strata) (`6328e2f1e`), [Upstream Maya PR #1579](https://github.com/mw00/project-maya/pull/1579).
