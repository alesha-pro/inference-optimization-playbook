# Quants: bits vs the number of experts in VRAM

Covers Qwen3.8-Flash-Next, DeepSeek V4.1 Flash, GLM-5.3-Flash, Hy4 Flash, Mirai quants of Qwen, Ling-3.2-air, and 2-bit IQ2 MoE kernels.

> **Read when:** you choose the bits for the experts or think about mixing quants. **Skip when:** the quant is fixed by the task. **Ledger tags:** `#quant`.

Decode speed under offload follows how many experts fit in VRAM and the cost of a miss (the size of an expert). Fewer bits → more experts in VRAM → fewer misses → faster. At the price of quality.

Qwen Flash-Next, Strata, 2 cards, 16K:

| Quant | Experts in VRAM | Prose | Code | KL to Q8_0 (Strata's number, ext) |
|---|---|---|---|---|
| IQ3_S | 16,869 | 138-147 | 164-166 | 0.144 |
| UD-IQ4_XS | 12,949 | 126-130 | 146-149 | 0.101 |
| UD-Q4_K_XL | 9,798 | 102-110 | 117-119 | 0.056 |

DeepSeek: Maya-S (experts 10.6-12.6 MB) vs UD-IQ3_S (13.8-18.8 MB): decode 70.1 vs 53.6 tok/s, full session 720 vs 992 s. The re-read on UD takes 2x longer, exactly by the bytes of the cold experts. The quality gap on our text is small: KL between them 0.029, and a battery of 150 answers did not tell them apart.

## Observations

- **Models lose quality to quantization at different rates.** GLM loses several times more than Qwen Flash-Next: 3 bits of GLM is about 2 bits of Qwen (by turboderp's KL charts, ext: GLM 2.05/3.05/4.05 = 0.19/0.068/0.035, Qwen 0.068/0.018/0.0067).
- **Mixed bits inside an expert.** GLM: gate/up at 2 bits + down at 3 bits gave 79% of experts in VRAM and 69 tok/s at KL 0.096. But "the third bit in down is free quality" was not confirmed: per unit of size, down is only ~17% more useful than gate/up. EXL3 quality is almost linear in the size of the experts.
- **KL and NLL do not catch garbage.** One DeepSeek quant (SAGE-EXL3, 1.62 bits) would have passed on logits, and on live generation it produced garbage in Russian. We caught it only by reading the output.
- **Mirai Flash-Next-S** (a trellis quant, experts at 2.4 bits on average): on 1 card decode 82-88 vs 74-84 for IQ3_S, peak RAM 41-42 GiB vs 53, prefill 20-25% slower. Mirai states KL 0.040 to bf16 (ext). Their Strata patch had a bug on 2 cards: the rotation constants were written only to the first card, and the output was "!!!!". The fix was found on our rig and Mirai accepted it.
- **A model "past VRAM" over PCIe 3.0 barely works.** Mirai 27B XS in llama.cpp with a tail of weights outside VRAM: decode 2.8-4.7 tok/s at 126K even with sparse reads. The author got 16-17 on PCIe 4.0 (ext). A dense model pulls its tail on every token, an MoE pulls only misses.

## Replacing the quant of experts only, and a hybrid (Hy4 Flash)

**The test.** Only the experts of the main trunk were changed. Attention, the output head, Engram and MTP stayed original. 123 expert tensors from an IQ2 file were moved into one GGUF, and the origin of all 1,415 tensors was verified. In the hybrid the most often called experts were kept in the original quant. The price of this decision depends on the *share of calls* that lands on those weights.

| 2 cards, CPU lane | Decode of short code, tok/s | Quality vs the base on 512 positions |
|---|---:|---|
| Original experts | 70 | top-1 88.3%, median KL 0.0047 |
| Hybrid, about a third of calls in the original quant | about 90 | at 37% original calls: top-1 77.0%, KL 0.041 |
| IQ2 | 126 | top-1 75.6%, KL 0.070 |

Speed and quality here were taken on different inputs. A control permutation of the same original experts between 4 cards by itself gave top-1 88.3% and KL 0.0054. The move to IQ2 changed the distribution much more.

On **1** card you can see it in resources too: on 49K of code, Q3 in RAM gave 1,528 / 37.0 tok/s (prefill / decode), IQ2 in RAM 1,534 / 57.6, IQ2 with Engram on NVMe 1,184 / 54.0. For a task that requires the original quant strictly, IQ2 is a separate mode, not a drop-in.

Kernel specialization for IQ2 on 2 cards lifted short decode from 92.6 to 99.2 tok/s. A new SWA kernel for 32 heads gave nothing on the same task: attention was about 2% of the step. Profile the quant, length and head count of the target config before writing kernels.

A hybrid by memory tier (more precise experts in VRAM, coarser ones in RAM) exists only as a calculation: for DeepSeek the scheme "UD in VRAM, Maya-S in RAM" gives KL ~0.078 at a speed between the 2 quants (calc, not run), and the reverse scheme is worse than both. The Hy4 hybrid above is a different split, by call frequency, and it was run: about 90 tok/s and KL 0.041, between the 2 quants, with speed and quality taken on different inputs.

## Lossless compression of experts (Hy4 Flash, stopped)

Idea: compress experts without loss and decode inside the kernel, to keep more of them resident. It freed about 0.725 GiB on the busiest card, and the 470,016 checked values matched. But on 12 Q3 experts latency grew from 21.71 to 326.25 µs, on Q4 from 23.35 to 192.10 µs.

Revisit if there is another way to decode, or if the residency gain covers the decode cost in a full step.

## The control permutation

On an MoE, moving the same experts between devices changes the summation order and can flip a routing decision. On Hy4 the gap between expert 16 and 17 could be about 0.0003. So "same weights, different placement" already gives top-1 88.3% and KL 0.0054 against the base.

Use this as the ruler for reading KL: a quant change that gives KL 0.005 is inside placement noise, one that gives 0.07 is not. See [15](15-quality-and-release-gates.md).

## Keep the expert weights and split the activations (Inkling 2 Mini, 2026-11-21)

On one RTX 3090, an experimental NVFP4 kernel represented each 16-value activation group with a scale and two signed-byte limbs. It expanded the existing FP4 weight codes in registers and used DP4A. On a 47-token prompt, enabling it for gate/up and down gave 120.29 tok/s with FP8 KV and the native context configured (399 timed tokens, one run). A direct FP16 tensor-core implementation of both products gave 108.08 tok/s. The original short-context decoder measured 112.51 tok/s.

The weights and the router stayed fixed. The two-limb approximation changes the low bits of activations. On 199 forced positions with FP16 KV, the mean KL divergence from the original decoder was 0.00003746 and all 199 top tokens matched. Keep the KV format fixed when measuring this kernel. Switching the original decoder from FP16 to FP8 KV alone gave mean KL 0.002491 on these positions.

The full decode configuration also applies the two-limb product to Q8 expert layers and stores BF16 copies of loop-gate weights whose low 16 bits are zero. All 28,311,552 gate weights passed that exactness check. On 795 forced next-token positions from three previously generated chat replies and two documentation and code excerpts, 781 top tokens agreed with the previous FP8-KV engine. Mean KL was 0.00259 and mean target NLL changed by −0.00291 nat/token. Individual continuations moved in both directions. These numbers cover the combined configuration, including its short-prefill kernels.

A follow-up compared the two-limb and scalar-expert paths at fixed FP8 KV. Exact BF16 storage for all 28,311,552 loop-gate weights left every vocabulary logit identical over 795 forced positions. On 96 paired GSM8K questions, the original engine and the new scalar-expert profile each solved the same 73. The two-limb profile with the original short-prompt arithmetic solved 71. The deployment retained the scalar expert products. A small KL on a single prompt was insufficient to select the activation approximation.

## Change codebook lookup while keeping the same products (Inkling 2 Mini, 2026-11-21)

An Ampere kernel mapped packed NVFP4 nibbles to signed high bytes of exact FP16 values with byte permutations. FP32 scalar products kept the original grouping and FMA order. Two interleaved 512-token Python continuations gave 116.33 and 116.60 tok/s, versus 112.62 and 112.83 for the original lookup. Across five fixed histories all 200,058 logits matched at each of 795 positions.

## NVFP4 experts on Ampere tensor cores (Inkling 2 Mini, 2026-11-21)

Ampere has no FP4 hardware. The kernel loads the 4-bit codes and their sub-block scale, makes each code times its scale an FP16 value in registers (exact: a code is at most 12, a ue4m3 scale at most 240 and at least 2^-10) and feeds `mma.m16n8k16`, FP32 sums, no decoded copy stored.

- A single warp on 16 rows was slower than the scalar kernel (100 against 118 tok/s): it waits for a block's bytes before asking for the next. 8 warps on the same 16 rows, each a stride of the row, with the next block loaded ahead, read 745 GB/s: 121.2 → 127.2 tok/s.
- The input as one FP16 value changed the top token in 9 of 399 forced positions; as 2 FP16 limbs (hi + lo) in 2 of the 8 MMA columns, which costs nothing, in 5 of 399, median KL 5.7e-5, less than the tensor-core attention's own change on that text (6 of 399, 1.7e-4). 96 GSM8K questions: 74 solved, 73 with the scalar kernels.
- The official checkpoint keeps the experts of layers 0-19 in NVFP4, those of layers 20-23 in MXFP8 and the dense part in BF16. A requant of the experts to another 4-bit format is a double quantization with nothing to win on speed; going below 4 bits (for 12 GB cards) has to be measured as a quality change.

## 2-bit IQ2_XS / IQ2_XXS MoE kernels: Q8_1 DP4A, full-warp MMA and AVX2 (2026-11-26)

On 280B MoE models quantized to 2.3 bpw (`IQ2_XS` / `IQ2_XXS`) across 4x RTX 3090 (`sm_86`) and Zen 2 (EPYC 7642):

- **Bit-invariant `Q8_1 __dp4a` decode (`QP-17`).** Quantizing activations per row to `Q8_1` with `__dp4a` and fixed-order `__fadd_rn` accumulation cut per-call decode latency by `-22%` to `-42%` vs BF16-activation scalar IQ2 dequantization. Keeping the reduction order fixed preserved `n=1 == verify_window` 100% bit-exact (`0/2048` bit diffs) with `< 0.001` KL vs the FP64 reference.
- **Full-warp `F16_SMEM` `uint4` prefill MMA and `sm_75` guard (`QP-18`).** For IQ2/IQ3 prefill on `sm_80+` Ampere Tensor Cores, widening the tile (`kTK=32 -> 64`) so all 256 threads in a block cooperatively dequantize into shared memory via vectorized `uint4` stores cut expert prefill latency by ~2.4-3.3x vs leaving half the block idle. Always guard Ampere Tensor Core MMA blocks with `__CUDA_ARCH__ >= 800`: missing guards let `sm_86` builds pass while silently breaking `sm_75` Turing targets until compiled with `CMAKE_CUDA_ARCHITECTURES="75;86"`.
- **AVX2+FMA CPU offload parity (`MS-17`).** If an engine ships only AVX-512 plus scalar CPU offload paths, Zen 2 (EPYC 7642) and AVX2-only hosts fall back to scalar execution, losing 9-12x on prefill and 2x+ on decode until an explicit AVX2+FMA lane is added ([06](06-cpu-and-ram.md)).

## Sparse-MLA hybrid KV quantization: FP16 vs INT8 (Ling-3.2-air, 2026-11-25, `PL-24`)

On Ling-3.2-air (only 7 gated MLA layers vs 35 KDA linear-attention layers), switching 32K context from FP16 KV to INT8 KV saves only `102 MiB` (40 of 20,480 expert slots). Alternated quiet 1x RTX 3090 `--bench` runs measured zero speed gain: `69.1 / 69.2 tok/s` (FP16) vs `69.1 / 68.0 tok/s` (INT8), and `56.14` vs `56.18 tok/s` at 30K-filled context. Meanwhile INT8 KV flipped 3 of 4 greedy exactness hashes (`KL 0.0001-0.016`). Keep FP16 KV as the default on sparse-MLA hybrids and leave INT8 KV as an opt-in knob for maximum context length.

## Non-uniform mixed `IQ2/IQ3` packs and broad Q8 decode limits (Qwen4-35B-A3B, 2026-12-06, `QP-19..20`)

### 1. Non-uniform `GSQ-RCO-IQ3_XXS` vs uniform 4-bit GGUF (`QP-19`)

On `Qwen4-35B-A3B` (35B/3B, 40 layers), the 14.03 GB ISTA-DASLab non-uniform pack `GSQ-RCO-IQ3_XXS` scored `8.369 PPL` on a 5-segment eval, beating the 23.0 GB `UD-Q4_K_XL` (`8.538 PPL`) while freeing ~9 GB on a single 24 GB RTX 3090 for 256K INT8 KV, a 213 MiB DFlash 2 drafter, and 16-24 batching slots (`SD-20`). It also cut per-token T=1 weight traffic from `2.509 GB` (`UD-IQ4_XS`: `1.964 GB` dense + `0.545 GB` routed) to `2.098 GB` (`1.720 GB` dense + `0.378 GB` routed), lowering the peak-bandwidth floor from `2.68 ms` to `2.24 ms`.

The trap of non-uniform packs is kernel coverage: `GSQ-RCO-IQ3_XXS` spreads 5 signed low-bit formats across 39/40 expert down layers (`1 IQ2_XXS, 1 IQ2_XS, 4 IQ2_S, 4 IQ3_XXS, 30 IQ3_S`) plus 1 `IQ1_M` gate/up layer. Missing any one format in the fused prefill path silently drops the whole layer to FP16 dequant fallback (`pp8192` collapsed to `1,857 tok/s` until all 5 fused INT8 TC down kernels were added, reaching `4,594-5,021 tok/s`, `PF-23`).

### 2. Broad single-plane Q8 `__dp4a` decode fails the 2K KL gate (`QP-20`, stopped)

On `qwen4moe` (`sm86/decode-v2-dp4a-moe`, commit `a54c46f24717`, 1x RTX 3090, 200 greedy tokens), we tested whether `__dp4a` `moe_down` and broad single-plane Q8 activation quantization (`MAYA_Q4_GPU_DECODE_Q8=1`) could push resident plain decode from `104-112 tok/s` toward `200 tok/s`:

| Candidate (`p2048`, 1x 3090) | `UD` `off` / `mtp` / `on` | `GSQ` `off` / `mtp` / `on` | `short24` mean KL vs FP32 | `p2048` mean KL vs FP32 |
|---|---|---|---|---|
| Baseline fast (`46a2f1ed`) | `103.9 / 103.5 / 103.4` | `112.4 / 162.9 / 213.1` | `0.00101` (UD) / `0.00044` (GSQ) | `0.16387` (UD) / `0.10324` (GSQ) |
| Default `dp4a` `moe_down` | `109.0 / 106.3 / 106.2` | `115.5 / 161.8 / 203.5` (`-4.5%`) | identical to baseline fast | identical to baseline fast |
| Broad Q8 (`DECODE_Q8=1`) | `115.3 / 120.5 / 120.3` | `123.5 / 163.7 / 192.3` | `0.00367` (UD) / `0.00333` (GSQ) | `0.18572` (UD) / `0.21729` (GSQ) |

Two lessons stopped the branch from merging into `main`:

1. **Bandwidth floor + activation quant overhead:** With `2.10-2.51 GB/tok` of weights (`2.24-2.68 ms` theoretical floor) and `0.34 ms/tok` spent quantizing activations under broad Q8 (`+0.10-0.19 ms/tok` over baseline), `200 tok/s` plain decode is unreachable by integer dot products alone, and default `dp4a` `moe_down` regressed `GSQ` `p2048 on` by `-4.5%` at identical draft acceptance.
2. **Short-prompt KL hides 2K accumulation on 40-layer GDN+QSA:** At `short24`, broad Q8 looked safe (`mean KL = 0.0033-0.0037`). At `p2048` over 200 tokens, mean KL jumped ~50x to `0.186-0.217` (`0.120-0.172` vs baseline fast). Disabling accelerated prefill dropped row-0 KL to `4e-11`, yet 200-row mean KL stayed `0.0476` (UD) and `0.1010` (GSQ), proving the drift accumulates across decode steps. Revisit only with two-limb / higher-precision residual planes or narrowly scoped non-sensitive projections.

## Transfer checklist

1. Count experts in VRAM for each candidate quant at your context, KV precision and drafter. Use [01](01-cost-model.md) to turn that into misses.
2. Take KL numbers only on one panel (one reference, the same windows). Do not mix panels or sources.
3. Run a control permutation to get the noise floor of your KL.
4. Read real output in every language you serve. Logit metrics missed garbage.
5. If you swap only the experts, verify the origin of every tensor in the resulting file.
