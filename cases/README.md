# Cases: the rig and the models

Numbers in this repo were taken on the hardware below unless they are marked (ext), (sim) or (calc), or the text names other hardware (the GLM domain atlas was recorded in the cloud). Read this page before you compare any number with your own.

## The rig

| What | Value | Why it matters |
|---|---|---|
| GPU | 4x RTX 3090 24 GB (Ampere sm_86), 96 GB VRAM, no NVLink | VRAM is short for these models, so everything is about offload |
| Bus | PCIe 3.0 x16 on every card (risers), P2P between cards works | 13 GB/s RAM→GPU per card, 52 GB/s for all 4 at once. A miss over the bus is expensive |
| CPU | AMD EPYC 7642 (Zen 2, 48 cores, AVX2, no AVX-512), 16 CCX with 16 MB L3 each | the CPU computes decode misses |
| RAM | DDR4 LRDIMM, the config changed many times (see below) | RAM bandwidth shows directly in decode when the CPU computes misses |
| GPU power | 300 W per card (220 W before Sep 26, 2026) | matters when old and new numbers are compared |

RAM history in 2026:

| Period | Config | STREAM Triad |
|---|---|---|
| until Oct 31 | 2 channels | about 30 GB/s |
| Nov 1 | 4 channels (NPS1, then NPS2) | |
| Nov 1-3 | 8 channels | 66-73 GB/s under load |
| Nov 4-7 | 7 sticks, then 4 sticks (NPS2) | ~41 GB/s on 4 sticks |
| from Nov 8 | 8 channels DDR4-2133, 503 GiB | 82 GB/s on 8 threads |

**Numbers taken on different RAM configs do not compare with each other.** The RAM config changed several times during the work and was the main source of confusion.

## The models

| Model | Experts | Picks per token | Notes | Case |
|---|---|---|---|---|
| DeepSeek V4.1 Flash | 40 layers × 384, top-6 + DSpark drafter (3 blocks × 128, top-3). 15,744 in total | 240 | Engram (n-gram tables) 161 GB | [deepseek-v4.1-flash.md](deepseek-v4.1-flash.md) |
| Qwen3.8-Flash-Next | 48 layers × 512, 24,576 in total | ~6B active parameters per token | n-gram (PLE) table 27-29 GB | [qwen3.8-flash-next.md](qwen3.8-flash-next.md) |
| GLM-5.3-Flash | 42 MoE layers × 288, top-8 + a shared expert, 12,096 in total | 336 | KV is almost free (34 linear attention layers of 45) | [glm-5.3-flash.md](glm-5.3-flash.md) |
| MiniMax-M3.1-Flash | 57 MoE layers × 128, top-4 + shared, 7,296 in total | 228 | an expert at 2 bits is ~15-18 MB, large | [minimax-m3.1-flash.md](minimax-m3.1-flash.md) |
| Hy4 Flash | 512 experts per layer, top-16 | | SWA and DSA attention layers, Engram 59 GiB, built-in MTP drafter, vision projector, 262,144 window | [hy4-flash.md](hy4-flash.md) |
| Inkling 2 Mini | 24 physical layers x 128, top-8; 48 logical visits | 384 | native 1M window, vision, global and sliding attention | [inkling-2-mini.md](inkling-2-mini.md) |
| Ling-3.2-air | 40 MoE layers x 512, top-8 + shared + MTP blk.42. 20,480 trunk routed experts | 320 | 124.4B/5.1B, 35 KDA + 7 gated MLA, 5.9M experts, 262K window, `qwen3_moe_vit` vision | [ling-3.2-air.md](ling-3.2-air.md) |
| Qwen4-35B-A3B | 40 MoE layers x 256, top-8 + shared. 10,240 routed experts | 320 | 35B/3B, 30 GDN + 10 QSA sparse attention, 4-stream HC, 11 GB PLE table, 248,320 vocab, MTP + DFlash 2, CPU vision | [qwen4-35b-a3b.md](qwen4-35b-a3b.md) |

Quants used for the main work:

- DeepSeek: our own Maya-S quant (experts IQ2-IQ3, 10.6-12.6 MB per expert, all experts 169 GB) and unsloth UD-IQ3_S (253 GB).
- Qwen Flash-Next: unsloth UD-IQ4_XS (experts 62 GB).
- GLM: EXL3 2.05 / 3.05 / 4.05 bpw and Maya-M.
- MiniMax: unsloth UD-Q2_K_XL and Maya-S.
- Hy4 Flash: AngelSlim Q3_K GGUF with MTP Q3_K and Q8 KV, plus an IQ2 expert set for the low-RAM modes.
- Ling-3.2-air: R3-test GGUF (58 GiB: IQ3_XXS gate/up + Q4_K down, edge layers Q4_K), Q8_0 (127 GiB oracle), and `mmproj` BF16 (829.1 MiB).
- Qwen4-35B-A3B: Unsloth UD-IQ4_XS (~20 GB) and ISTA-DASLab non-uniform GSQ-RCO-IQ3_XXS (14.03 GB: 39/40 layers signed IQ2/IQ3 down, 1 layer IQ1_M gate/up) + 213 MiB DFlash 2 drafter + CPU `mmproj-F16`.

Engines: Strata, its Maya forks (for DeepSeek, GLM, MiniMax, Hy4, Inkling, Ling), our fork of exllamav3, llama.cpp and vLLM.

## Traits, and what stayed in the working setup

Find the column closest to your model by traits, not by name.

| | DeepSeek V4.1 Flash | Qwen3.8-Flash-Next | GLM-5.3-Flash | MiniMax-M3.1-Flash | Hy4 Flash | Inkling 2 Mini | Ling-3.2-air | Qwen4-35B-A3B |
|---|---|---|---|---|---|---|---|---|
| Experts per layer | 384, top-6 | 512 | 288, top-8 + shared | 128, top-4 + shared | 512, top-16 | 128, top-8 | 512, top-8 + shared (8 groups, top-4) | 256, top-8 + shared |
| Routing skew | strong: top-100 cover 70% of picks | strong: ~24% of experts in VRAM give 74-79% hits | weak: the cold half gets 41% of picks | weak: profile 64-69% vs random 61% (sim) | not classified. Input stats cover 48% of generation picks, the answer's own stats 96% | not measured | not measured globally; live hits 83-96% on 1 card (~32% VRAM) and 97-99.8% on 2 (~73%) | 100% resident on 1 card (no offload) |
| Size of 1 expert | 10.6-12.6 MB (Maya-S) | | 9.4 MB at 3.05 bpw | ~15-18 MB at 2 bits | | 4.3 MiB NVFP4 or 8.1 MiB Q8_0 | ~2.61 MB (R3: IQ3_XXS + Q4_K) | ~1.37 MB avg (`GSQ-RCO-IQ3_XXS`), ~1.95 MB (`UD-IQ4_XS`) |
| Side table | Engram 161 GB | PLE 27-29 GB | | | Engram 59 GiB | none identified | none (ViT `mmproj` 829 MiB streamed on demand) | PLE 11 GB (on disk/RAM), CPU vision `mmproj` (0 MiB VRAM) |
| Engine | Maya | Strata | exllamav3 fork, Maya | maya-mm3 | Maya | maya-ik2 | `maya-ling` | Strata (`6328e2f1e`), Maya `qwen4moe` (PR `#1579`) |
| Cards | layer split on 4 | layer split, 2 are enough for decode | TP when fully in VRAM | layer split | TP on 4, TP with a CPU lane under partial placement | 1 | layer split on 1-4 (100% resident on 3-4) | 1 (2 for continuous batching) |
| A miss is served by | CPU lane | CPU | PCIe copy (Maya-M), VRAM cache (TP fork) | CPU lane | CPU lane | managed global KV can spill to host RAM | CPU lane (`kCpu` on 1 card), CUDA-graphed VRAM cache (`kGpu` on 2), buffered NVMe under cgroup RAM caps | none (10,240/10,240 resident in VRAM) |
| Drafter | DSpark | DFlash2, threshold 0.5, Cyrillic draft vocabulary | MTP with draft length 1 | DSpark with a cost-based window | native MTP, adaptive width | official DSpark Mini | native `blk.42` MTP, `--drafting auto` + suffix lookup, exact KDA rollback | DFlash 2 (Strata, 213 MiB) or native MTP + lookup (Maya `qwen4moe`, bit-exact `off==mtp==on`) |
| One of the big gains | prefill 32K 430 → 2,199 tok/s (DMA for all formats and more) | DFlash2: +44-46% decode | TP: 48.3 → 66-68 tok/s | K/V gathered into VRAM: prefill 64K ×3.3 | block and tile: 1-card prefill ×3.4-3.6 (full build) | all experts stay resident at short depth with a 1M window configured | 32K prefill 248 → 3,119 (2x) and 2,230 → 5,439 tok/s (4x); 260K decode +64.4%; MTP up to 143.8 tok/s | Strata GSQ prefill `pp8192` 2,248 → 5,021 tok/s, 1-card solo up to 1,004 tok/s / batch 550; Maya `qwen4moe` `pp8192` 1,460 → 3,294 tok/s, `p2048 on` up to 220.1 tok/s |
| The surprise | a short test promised +27%, real generation gave +2% | 46 CPU threads dropped decode to 20-60 tok/s | DIMM heat: 22.7 → 6.6 tok/s in minutes | the "service profile" was ~300 tokens of 1 session | the first turn matched, the second diverged | copy throughput depends on the continuation | skipping `pf_pipe_x` at 100% VRAM made 4 cards slower than 2; `O_DIRECT` lost 45-92% to buffered cache under cgroup caps | non-uniform GSQ-RCO beat 23 GB Q4_K_XL on PPL but fell back to FP16 prefill on 39/40 layers until 5 IQ down kernels were added; broad Q8 passed short-24 KL (`0.003`) while blowing 2K KL (`0.19-0.22`) |

An empty cell means the source notes do not state it.

## Which case is closest to your model

| Your model looks like | Start with |
|---|---|
| Strong routing skew, many experts per layer | Qwen3.8-Flash-Next, DeepSeek V4.1 Flash |
| Weak global skew, few large experts | MiniMax-M3.1-Flash, GLM-5.3-Flash |
| Fits fully in VRAM at low bits on several cards | GLM-5.3-Flash (TP section) |
| A huge side table next to the weights | DeepSeek (Engram 161 GB), Hy4 Flash (Engram on NVMe) |
| A fresh port into a new engine, from parity to release | Hy4 Flash, Ling-3.2-air |
| 1 or 2 consumer GPUs and a lot of RAM | Hy4 Flash, Qwen3.8-Flash-Next, Ling-3.2-air |
| Fits 100% on 1x 24 GB GPU with deep KV + drafter | Inkling 2 Mini, Qwen4-35B-A3B |
