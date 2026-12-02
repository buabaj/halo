# Four exact changes to Inkling-2-Mini's SFT step, measured on one H200 on 2 December

Track `opt-inkling`, category SFT step time, row `inkling2-mini-sft-lora-1gpu`, model `thinkingmachines/Inkling-2-Mini`.

## Decision

The plan holds for long rows and is behind for short ones. Four changes are in, each computes the same function as before, and every loss check of the kit passes with all four together. A row of 8,192 tokens trains 23.7% faster, and a row of 32,768 tokens, which runs out of memory on the base, fits the card at 109.4 GiB. A row of 1,024 tokens trains at a rate the kit cannot tell from the base's, and the brief's reason for expecting a gain there did not survive the measurement.

The fourth change, the fused softcapped SwiGLU (W2), touches two files on Halo's sensitive list. The participant approved the account in [W2, approved and measured](#w2-approved-and-measured) before it was written.

## What ran

- One NVIDIA H200 on Modal, image `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, torch 2.11.0+cu130, transformers 5.24.1, CUDA 13.0. The driver version was not recorded today. The profile of 1 December, on the same GPU type and image, recorded 620.70.06.
- Base `6fe2d75d1a099a2a4648d18ea526f0fc8f463ff2`, the tip of Halo's `competition` branch, merged into `work` this morning. `base_commit` in the manifest moved to it.
- The kit's own `compare.py run`, at the points `1024x1` and `8192x1`, 3 repeats a side, 25 steps, seed 42. A run of two points prints no result block, so these are development numbers.
- The kit's `compare.py measure` for the two fit tests, one launch each.

## The four changes

| Commit | Change | Halo files | Lines in `halo/` |
|---|---|---|---|
| `172564e7` | W1. The fused loss scores Inkling 2's softcapped head | `liger/cross_entropy.py`, `liger/family_specs.py`, `models/head_transform.py` | +32, −26 |
| `f3bbcc70` | W3. The unweighted RMS norm runs on torch's fused kernel | `liger/family_specs.py`, `liger/fused_modules.py`, `liger/applier.py` | +37, −7 |
| `1feae3c8` | W4b. Mini's message read stacks the previous pass once | `models/families/inkling2.py` | +15, −2 |
| `1786d904` | W2. The softcapped SwiGLU runs in the fused GLU kernel pair | `kernels/fused_glu.py`, `distributed/expert_parallel/families/inkling2.py` | +49, −10 |

The first three touch no path in `.github/sensitive-paths`, and W2 touches two. W1, W3 and W2 serve Inkling 2 Small as well as Mini, since both families share the specs' roles and the expert layer. Together the four change 132 lines and remove 44 in `halo/`.

W1 does not follow the brief's route. The brief sent SFT through `chunked_head_logprobs`, which computes logits in fp32. Halo already carried Liger's fused linear cross-entropy with a softcap and a vocabulary cut for context parallelism, and its kernel reads the same bf16 logits the head produces. W1 lifts the refusal in the SFT forward and declares the head on both Inkling 2 specs, with the fused loss as their default.

## Results from the kit

Rates are tokens per second per GPU, the median of 3 repeats. The changes are cumulative.

| Head | 1k×1 base → head | 1k speedup | 8k×1 base → head | 8k speedup | 8k peak, base → head |
|---|---|---|---|---|---|
| W1 (`172564e7`) | 1,063.8 → 1,060.5 | 1.000 | 2,746.2 → 2,761.8 | 1.000 | 84.2 → 72.4 GiB |
| W1 and W3 (`f3bbcc70`) | 1,109.3 → 1,121.0 | 1.000 | 2,749.8 → 3,012.1 | 1.095 | 84.2 → 72.4 GiB |
| W1, W3 and W4b (`a9ea35cb`) | 1,049.5 → 1,070.0 | 1.000 | 2,741.1 → 3,022.4 | 1.103 | 84.2 → 66.2 GiB |
| All four (`1786d904`) | 1,200.6 → 1,250.6 | 1.000 | 2,749.4 → 3,402.3 | 1.237 | 84.2 → 64.3 GiB |

The kit counts a speedup inside a point's noise margin as exactly 1.000. The margin at 1k was 6.9%, 7.3%, 4.2% and 10.5% in the four runs, because the base's own launches ranged from 990 to 1,228 tokens a second there. At 8k it was 3.0%, 3.1%, 1.5% and 6.3%.

Every check passed in every run: `finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band` and `loss_mean`.

| Head | Step-1 loss at 1k, base and head | `loss_mean` at 1k | `loss_mean` at 8k |
|---|---|---|---|
| W1 | 1.27436 and 1.27436 | 0.79657 and 0.79586 | 0.85094 and 0.85063 |
| W1 and W3 | 1.27436 and 1.27608 | 0.79657 and 0.79691 | 0.85094 and 0.85246 |
| W1, W3 and W4b | 1.27436 and 1.27608 | 0.79657 and 0.79624 | 0.85094 and 0.85187 |
| All four | 1.27436 and 1.27383 | 0.79657 and 0.79525 | 0.85094 and 0.85111 |

W1 leaves the forward untouched up to the head, and its step-1 loss equals the base's to the last digit. W3 changes rounding inside the layers and moves the step-1 loss by 0.14%. W4b changes no forward value, so its step-1 loss equals W3's.

## Memory

| Row, batch 1 | Base | W1, W3 and W4b | All four |
|---|---|---|---|
| 1,024 tokens | 53.6 GiB | 51.4 GiB | 51.1 GiB |
| 8,192 tokens | 84.2 GiB | 66.2 GiB | 64.3 GiB |
| 16,384 tokens | 119.2 GiB (1 December, on the old base) | 83.2 GiB | not measured |
| 32,768 tokens | out of memory | 117.2 GiB, 2,458.5 tokens/s | 109.4 GiB, 2,690.8 tokens/s |

From 1,024 to 32,768 tokens the peak now grows 1.84 GiB per 1,000 tokens, against 4.27 GiB on the base of 1 December. Before W2 it grew 2.07 GiB. The brief's target was 2.0 GiB or less.

After W1 alone, 32,768 tokens still ran out of memory, inside the expert activation, and the brief's estimate that W1 would make it fit was wrong. W4b removed a further 6.2 GiB at 8,192 tokens, which is what brought 32k under the card's 139.8 GiB.

The kit does not reward any of this. It reports peak memory and never scores it, it searches the largest batch on the base alone, and a point only the head fits stays out of the gain. The README at the tip also lists the `other` category on Inkling 2 among the changes no row measures.

## Where the backward goes

The profile of 1 December could not assign the backward of small operators to modules. A second pass over the same traces follows the profiler's link from each autograd node to the forward operator that built it. The tables are in `../profile-inkling2-mini/report.md`, section 3. Per extra 1,024 tokens, of 333.4 ms of GPU time:

| Component, forward, recompute and backward together | Share |
|---|---|
| Attention kernel | 18.8% |
| Block residual | 17.7% |
| Attention projections, clips, convolutions and bias | 16.3% |
| Expert routing, activation and combine | 14.6% |
| Message read and gates | 13.5% |
| Expert GEMMs | 10.6% |

Read by class, the unweighted RMS norm took 13.8%, the two softcaps of the expert activation 5.3%, and the L2 clips and log scales 3.4%. That put the norm ahead of the SwiGLU, so W3 was built before W2.

## Microbenchmarks

One forward and backward at one row's shapes, on the H200, 30 timed calls after 5 warm-up calls. The fused candidates agree with the eager module to the same error against fp64.

| Chain | Tokens | Eager | Fused | Kernel launches, eager and fused |
|---|---|---|---|---|
| Softcapped SwiGLU, `[tokens×8, 2×1152]` bf16 | 1,024 | 689 µs | 119 µs (prototype Triton kernel) | 28 and 2 |
| Softcapped SwiGLU | 16,384 | 9,636 µs | 1,295 µs | 28 and 2 |
| Softcapped SwiGLU, Halo's kernel after W2, second run | 1,024 | 687 µs | 200 µs | 28 and 2 |
| Softcapped SwiGLU, Halo's kernel after W2, second run | 16,384 | 9,630 µs | 1,049 µs | 28 and 2 |
| Unweighted RMS norm, `[1, tokens, 2304]` fp32 | 1,024 | 293 µs | 75 µs (`F.rms_norm`) | 16 and 2 |
| Unweighted RMS norm, fp32 | 16,384 | 971 µs | 243 µs | 16 and 2 |
| Unweighted RMS norm, bf16 | 16,384 | 1,299 µs | 111 µs | 20 and 2 |

`torch.compile` of the SwiGLU formula took 273 µs at 1,024 tokens and 3,725 µs at 16,384, slower than the Triton prototype at both. The prototype also held 3.5 GiB of transient memory at 16,384 tokens where the eager module held 6.0 GiB. Both chains pass gate G2, which asks for at least 1.5 times on GPU time or fewer launches.

## The short step is not bound by launch count

The brief assumed the 1,024-token step waits on the host launching about 40,000 small kernels. W3 removed about 6,900 of the 40,398 launches the profile counted, and the microbenchmark shows the host issuing the norm four times faster. The step at 1,024 tokens did not change: the base's three launches had median step times of 1.019, 0.917 and 0.905 s, and the head's 0.909, 0.927 and 0.911 s.

What does bound it is not known yet. A first wall-time sample of the head, taken inside the training process every 2 ms, has the main thread waiting on the backward for 58.5% of the step, and about 10% of the step falls on the lines around the short convolutions' `causal_conv1d` call. The sample is one launch, and it cannot see inside a C call that holds the interpreter lock, so it points at a suspect and proves nothing.

This matters for the gain. Of the points both sides fit, two are batch 1 at 1,024 and 2,048 tokens, where the step took the same time at both lengths on 1 December. The others should carry at least 4,096 tokens a step, once the kit has searched the largest batch, which no run has done yet. From that size up the profile and the 8k result show the step bound by the GPU, which is where fusing small operators shortens the step.

## The loss band at 1k×1 can come close

The base is deterministic on this row: its three repeats give identical losses. The kit then judges each step's loss against a flat 5% band. A change that only moves rounding still drifts from the base after the first optimizer step, because Adam's first update is close to a sign of the gradient, and elements near zero flip.

At 1k×1 the largest gap from step 3 on was at step 4 in both runs read step by step: 4.16% with W1, and 4.10% with W1 and W3. At 8k×1 the largest was 0.57%. With all four changes the largest gap at 1k×1 was 1.32%, at step 13, and 0.21% at 8k×1. Each change re-rolls the drift, so a margin under one percentage point can come back. The row has no `loss_band_floor` in `rows.yaml`, and the kit's doc says its constants were fitted on other rows.

## Corrections to the brief

1. W1 goes through Liger's kernel, as above, and needs no sensitive path.
2. After W1 alone a 32k row does not fit. It fits after W4b.
3. A memory-only change scores exactly 1.000 on this row, and Inkling 2 has no row for `other`.
4. The short-row step is not bound by kernel launches, so the brief's 1.25 to 2.2 times at 1k×1 has no measured basis yet.
5. The softcapped SwiGLU does not run in the Liger spec's `glu_mlp` role. Halo's expert layer runs it, so W2 belongs in `halo/kernels/fused_glu.py` and in `halo/distributed/expert_parallel/families/inkling2.py`.
6. Halo's competition branch moved 16 commits past the first base, and on Inkling a model message's thinking and tool calls now train with its answer. Numbers from 1 December are a profile of the old base.

## W2, approved and measured

The participant approved the account below on 2 December, and the change is commit `1786d904`.

- **Mechanism.** The expert activation, `softcap(gate, 4) · sigmoid(gate) · softcap(up, 25)`, runs as transformers' eager module on fp32 copies, 28 kernel launches for a forward and backward. W2 adds a softcapped mode to the Triton kernel pair in `halo/kernels/fused_glu.py`, with an eager fallback for CPU and for `HALO_FUSED_GLU=0`. `EPInkling2MoELayer._adopt_expert_compute` in `halo/distributed/expert_parallel/families/inkling2.py` then holds that combine in place of the module's forward, and the packed path reads the `[gate | up]` buffer without a copy.
- **Blast radius.** The expert layer serves Inkling 2 Small and Mini at EP1, at EP 2 and above, under ETP and over frozen quantized experts. No other family uses it. In the kernel file the SiLU, tanh-GELU and clamped modes keep their code, and their GPU tests cover that.
- **Dependencies.** None change, so there is no re-lock and no image rebuild.
- **Kernel loading.** The new mode has to compile in the expert layer's warm-up, never in a step.
- **Parity.** The kernel computes in fp32 and rounds once to bf16, as the eager module does. Triton's `tanh` and torch's can differ in the last fp32 bit, so the drift is of the same kind as W3's.
- **Expected effect (estimate).** 5 to 10% at long rows, and about 2.6 GiB less at the peak of a 16,384-token row.

Measured, W2 took the 8k speedup from 1.103 to 1.237, the 8k peak from 66.2 to 64.3 GiB, and the 32k row from 117.2 GiB at 2,458.5 tokens a second to 109.4 GiB at 2,690.8. The GPU test of the kernel pair passes with the new mode, in fp32 and bf16, packed and split, and all 24 expert layers log `glu_combine=softcapped_silu` where the base logs `glu_combine=forward`.

## What is next

1. Two clean sampler launches at 1,024 tokens, base and head, to find what the short step waits on.
2. The block residual, the largest component left that is neither a matmul nor the attention kernel. It lives in `halo/models/families/inkling2.py`, which is not a sensitive path.
3. W6, the launch and cast counter as a test.

## Caveats

- Each kit run is 3 repeats on a rented node, and the 1k point is noisy there.
- The W1 run recorded its head as modified, because Modal's mount leaves out two symlinks of the checkout. The later runs restore them and record a clean head.
- The fit tests, the microbenchmark and the wall-time samples ran once each.
- In Modal's sandbox 48 of Halo's CPU tests fail and 29 error on the unmodified base, most of them multi-rank Gloo tests. The changes add no failure to that list, and the GPU kernel test passes on `c409ad68`.
- Shares from the profile come from the base of 1 December, before the merge.

## Spend

About $11 on 2 December (estimate: 130 minutes of H200 at $4.54 an hour, plus CPU runs), and about $21 of the $30 balance in all (estimate). Modal's dashboard has the exact figure.

## Files

- `w1-fused-loss/`, `w3-unweighted-norm/`, `w4b-message-read/`, `w2-softcapped-swiglu/`: the kit's `result.json` of each run, and per-step recordings of the first two.
- `fit-32k-16k-head-c409ad68.json` and `fit-32k-head-1786d904.json`: the fit launches before and after W2.
- `microbench-swiglu-norm-h200.json` and `microbench-swiglu-norm-h200-with-halo-kernel.json`: the microbenchmark's two runs, produced by `mini_profile/microbench.py`.
- `wall-sampler/`: the two wall-time samples, produced by `mini_profile/wall_sampler.py`. The base's caught kernels still compiling and describes no steady step.
