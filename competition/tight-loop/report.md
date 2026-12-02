# Seven exact changes to Inkling-2-Mini's SFT step, measured on one H200 on 2 December

Track `opt-inkling`, category SFT step time, row `inkling2-mini-sft-lora-1gpu`, model `thinkingmachines/Inkling-2-Mini`.

## Decision

The work is ahead of the brief's schedule and past its target at the two points measured. Seven changes are in, each computes the same function as before, and every loss check of the kit passes with all seven together. A row of 8,192 tokens trains 52.6% faster and a row of 1,024 tokens 15.2% faster, the first run in which the short row leaves the kit's noise margin. A row of 32,768 tokens, which runs out of memory on the base, fits the card at 105.2 GiB.

Three of the seven are not in the brief. They are Triton kernel pairs for the block attention residual, Mini's message gate and the static short convolution, which a profile of the fourth change's head ranked first among what was left. None touches a path in `.github/sensitive-paths`. The fourth change, the fused softcapped SwiGLU (W2), touches two, and the participant approved the account in [W2, approved and measured](#w2-approved-and-measured) before it was written.

Two things are open. The Modal balance has about $2 left (estimate), and the subset run, the full 12-point run and any further kernel wait on the credits. The change in `halo/` has grown to 963 added lines, and the judges score a small change, so the next kernels have to be weighed against that.

## What ran

- One NVIDIA H200 on Modal, driver 620.70.06, image `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, torch 2.11.0+cu130, transformers 5.24.1, CUDA 13.0. The kit ran on 8 host CPUs and the profile on 24.
- Base `6fe2d75d1a099a2a4648d18ea526f0fc8f463ff2`, the tip of Halo's `competition` branch, merged into `work` this morning. `base_commit` in the manifest moved to it.
- The kit's own `compare.py run`, at the points `1024x1` and `8192x1`, 3 repeats a side, 25 steps, seed 42. A run of two points prints no result block, so these are development numbers.
- The kit's `compare.py measure` for the fit tests and for the message gate alone, one launch each.
- Kernel tests on one L4 while writing, then on the H200.

## The seven changes

| Commit | Change | Halo files | Lines in `halo/` |
|---|---|---|---|
| `172564e7` | W1. The fused loss scores Inkling 2's softcapped head | `liger/cross_entropy.py`, `liger/family_specs.py`, `models/head_transform.py` | +32, −26 |
| `f3bbcc70` | W3. The unweighted RMS norm runs on torch's fused kernel | `liger/family_specs.py`, `liger/fused_modules.py`, `liger/applier.py` | +37, −7 |
| `1feae3c8` | W4b. Mini's message read stacks the previous pass once | `models/families/inkling2.py` | +15, −2 |
| `1786d904` | W2. The softcapped SwiGLU runs in the fused GLU kernel pair | `kernels/fused_glu.py`, `distributed/expert_parallel/families/inkling2.py` | +49, −10 |
| `d0f3ecb8` | The block attention residual runs on one kernel per direction | `kernels/attention_residual.py` (new), `models/families/inkling2.py` | +285 and wiring |
| `d7784df4` | Mini's message gate runs on two kernels per direction (W4a and W4c in one) | `kernels/message_gate.py` (new), `models/families/inkling2.py` | +207 and wiring |
| `da24b794` | The static short convolution runs on one kernel per direction | `kernels/short_convolution.py` (new), `models/families/inkling2.py` | +190 and wiring |

Commit `d200d356` holds fixes from a review of the first two kernels, described under [The three kernels](#the-three-kernels). Together the seven add 963 lines and remove 56 in 11 files of `halo/`. The three kernel files are 682 of those lines, and `models/families/inkling2.py`, which holds the wiring, the layouts and the warm-ups, gained 164.

W1, W3, W2, the residual and the convolution serve Inkling 2 Small as well as Mini, since both families share the specs' roles, the expert layer and the patched classes. The message gate and W4b are Mini's alone.

W1 does not follow the brief's route. The brief sent SFT through `chunked_head_logprobs`, which computes logits in fp32. Halo already carried Liger's fused linear cross-entropy with a softcap and a vocabulary cut for context parallelism, and its kernel reads the same bf16 logits the head produces. W1 lifts the refusal in the SFT forward and declares the head on both Inkling 2 specs, with the fused loss as their default.

## Results from the kit

Rates are tokens per second per GPU, the median of 3 repeats. The changes are cumulative.

| Head | 1k×1 base → head | 1k speedup | 8k×1 base → head | 8k speedup | 8k peak, base → head |
|---|---|---|---|---|---|
| W1 (`172564e7`) | 1,063.8 → 1,060.5 | 1.000 | 2,746.2 → 2,761.8 | 1.000 | 84.2 → 72.4 GiB |
| W1 and W3 (`f3bbcc70`) | 1,109.3 → 1,121.0 | 1.000 | 2,749.8 → 3,012.1 | 1.095 | 84.2 → 72.4 GiB |
| W1, W3 and W4b (`a9ea35cb`) | 1,049.5 → 1,070.0 | 1.000 | 2,741.1 → 3,022.4 | 1.103 | 84.2 → 66.2 GiB |
| With W2 (`1786d904`) | 1,200.6 → 1,250.6 | 1.000 | 2,749.4 → 3,402.3 | 1.237 | 84.2 → 64.3 GiB |
| With the block residual (`d51fd112`) | 1,079.6 → 1,138.4 | 1.000 | 2,752.6 → 3,827.4 | 1.390 | 84.2 → 63.2 GiB |
| All seven (`da24b794`) | 1,061.1 → 1,222.2 | 1.152 | 2,734.2 → 4,173.6 | 1.526 | 84.2 → 62.9 GiB |

The kit counts a speedup inside a point's noise margin as exactly 1.000. The margin at 1k was 6.9%, 7.3%, 4.2%, 10.5%, 7.5% and 4.6% in the six runs, and at 8k 3.0%, 3.1%, 1.5%, 6.3%, 8.1% and 2.2%. With the block residual the 1k rate was 5.4% above the base's, inside that run's margin. In the last run the head's three launches gave 1,201.9, 1,222.2 and 1,224.2 tokens a second against the base's 1,048.6, 1,061.1 and 1,073.0.

One launch of the message gate without the convolution (`d200d356`) gave 4,031.3 tokens a second at 8k and 1,113.0 at 1k. Read against the runs before and after, the gate adds about 5% at 8k and nothing measurable at 1k, and the convolution about 3.5% at 8k and most of the gain at 1k. These come from single launches in different containers, so they rank the two changes and no more.

Every check passed in every run: `finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band` and `loss_mean`. The time to the first step did not grow with the kernels' warm-ups: 54.7 and 56.2 s on the base at the two points, 53.2 and 54.2 s on the head.

| Head | Step-1 loss at 1k, base and head | `loss_mean` at 1k | `loss_mean` at 8k |
|---|---|---|---|
| W1 | 1.27436 and 1.27436 | 0.79657 and 0.79586 | 0.85094 and 0.85063 |
| W1 and W3 | 1.27436 and 1.27608 | 0.79657 and 0.79691 | 0.85094 and 0.85246 |
| W1, W3 and W4b | 1.27436 and 1.27608 | 0.79657 and 0.79624 | 0.85094 and 0.85187 |
| With W2 | 1.27436 and 1.27383 | 0.79657 and 0.79525 | 0.85094 and 0.85111 |
| With the block residual | 1.27436 and 1.27970 | 0.79657 and 0.79807 | 0.85094 and 0.85134 |
| All seven | 1.27436 and 1.27988 | 0.79657 and 0.79503 | 0.85094 and 0.85068 |

W1 leaves the forward untouched up to the head, and its step-1 loss equals the base's to the last digit. Every later change except W4b moves rounding inside the layers, and the step-1 loss moves with it, by 0.43% at most. The kit allows 1%.

## Memory

| Row, batch 1 | Base | W1, W3 and W4b | With W2 | With the block residual |
|---|---|---|---|---|
| 1,024 tokens | 53.6 GiB | 51.4 GiB | 51.1 GiB | 51.0 GiB |
| 8,192 tokens | 84.2 GiB | 66.2 GiB | 64.3 GiB | 63.2 GiB |
| 16,384 tokens | 119.2 GiB (1 December, on the old base) | 83.2 GiB | not measured | not measured |
| 32,768 tokens | out of memory | 117.2 GiB, 2,458.5 tokens/s | 109.4 GiB, 2,690.8 tokens/s | 105.2 GiB, 2,931.9 tokens/s |

From 1,024 to 32,768 tokens the peak now grows 1.71 GiB per 1,000 tokens, against 4.27 GiB on the base of 1 December. The brief's target was 2.0 GiB or less. With all seven changes the 8k peak is 62.9 GiB, and 32k was not measured again.

After W1 alone, 32,768 tokens still ran out of memory, inside the expert activation, and the brief's estimate that W1 would make it fit was wrong. W4b removed a further 6.2 GiB at 8,192 tokens, which is what brought 32k under the card's 139.8 GiB.

The kit does not reward any of this. It reports peak memory and never scores it, it searches the largest batch on the base alone, and a point only the head fits stays out of the gain. The README at the tip also lists the `other` category on Inkling 2 among the changes no row measures.

## Where the step went after W2

A profile of head `1786d904` at 1,024 and 8,192 tokens chose the next changes. At 8,192 tokens the GPU was busy for 2,370 ms of each step, by kernel time in the trace:

| Component, forward, recompute and backward together | GPU time per step | Share |
|---|---|---|
| Attention kernel (compiled FlexAttention) | 677 ms | 28.6% |
| Attention projections, clips, convolutions and bias | 472 ms | 19.9% |
| Block residual | 315 ms | 13.3% |
| Message read and gates | 289 ms | 12.2% |
| Expert GEMMs | 260 ms | 11.0% |
| Expert routing, activation and combine | 114 ms | 4.8% |

The block residual and the message gates were the two largest chains of small operators with one owner each, so they went first. Copies of one `[1, 8192, 2304]` state, most of them casts between bf16 and fp32, ran 2,675 times a step and took 121 ms.

At 1,024 tokens the GPU was busy 429 ms of a step that takes about 820 ms unprofiled, and the 17 synchronizations in a profiled step of 1,970 ms wait 34 ms in all. The short step is therefore bound by the host and by nothing it waits on. Host time by module class put the expert layer first (198 ms of profiled self time in the forward), the linear projections second (197 ms) and the static short convolution third (158 ms), ahead of the sliding attention (136 ms), the block residual (71 ms) and the message gate (65 ms). The convolution's commit message, `da24b794`, calls it the largest host cost. That is wrong, it is the third, and the branch is not rewritten to fix a message.

## The three kernels

Each follows the pattern Halo already uses for the hyper-connection and gated-residual kernels: an autograd function around one Triton kernel per direction, the eager form kept for CPU, and a warm-up registered with `register_kernel_warmup` so the kernels compile at load.

- **Block attention residual.** Each decoder layer calls it twice. The eager form stacks the finished blocks with the partial one, casts the stack to fp32, normalizes it and runs two matmuls, and the graph holds those copies to the layer's backward. The kernel reads the blocks and the partial state where they lie, in their own dtypes, and keeps only the softmax weights, the logits and the norms. Its backward is a closed form, checked against autograd in fp64 before the kernel was written.
- **Message gate.** A looped layer runs four gates in each later pass, 96 a forward. One kernel writes the normalized hidden state and message side by side in the down projection's dtype, and one computes `(1 - tanh(forget)) * hidden + tanh(gain) * message`. The three projections stay each module's own call, so a PEFT adapter on one still trains, which a CPU test holds.
- **Short convolution.** The eager form casts to fp32, transposes for the `causal_conv1d` extension, adds the residual, divides and casts back. The kernel does all of it on the `[batch, tokens, channels]` states, reads a padding mask, and takes any channel count, where the extension refuses one that is not a multiple of 8. A packed row, a KV cache and the dynamic convolutions keep the eager forms.

All three compute in fp32 and round once at the store, as the eager forms do, and no program shares an output with another, so a run repeats bit for bit. They run outside autocast only.

A fresh agent reviewed the first two kernels from the code alone. It found no input for which the kernel path returns a wrong value or gradient. Commit `d200d356` fixes what it did find:

1. With fp32 gate projections behind a bf16 down projection, the gate rounded each projection's gradient to bf16 before their sum, where the eager gate sums in fp32 and rounds once. The gate now casts to fp32 once between the projections.
2. Under autocast the eager forms compute at the autocast dtype, so the kernels' fp32 result would be a different computation. The dispatch now leaves those calls eager.
3. The residual's tile passed 32 columns at a time for eight blocks under three queries, which took 17.1 ms at Inkling-2-Small's width against 3.9 ms for one query. With a floor of 128 columns it takes 5.6 ms.
4. The tests gained the release's dtype layout for the gate, the queries' gradient past one chunk of rows, and a checkpointed step of the tiny Mini model that must match its eager step and compile nothing its own warm-ups had not.

The review also showed two limits that stay, and the model page states them. The warm-ups read the dtypes the model holds when it is finalized on CUDA, so a run under FSDP2 with fp32 masters, or one whose model reaches its GPU after finalization, compiles these kernels in its first step.

## Where the backward went on the first base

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

The block residual at Mini's width, one query, bf16 blocks and an fp32 partial state, from `mini_profile/residual_bench.py`:

| Tokens | Finished blocks | Eager, time and peak above the inputs | Kernels |
|---|---|---|---|
| 1,024 | 4 | 0.47 ms, 0.16 GiB | 0.21 ms, 0.01 GiB |
| 8,192 | 1 | 2.03 ms, 0.53 GiB | 0.22 ms, 0.07 GiB |
| 8,192 | 4 | 2.91 ms, 1.27 GiB | 0.34 ms, 0.07 GiB |
| 16,384 | 4 | 5.76 ms, 2.53 GiB | 0.65 ms, 0.14 GiB |

At 1,024 tokens both forms are bound by the host, so the kernel's 0.21 ms is the time to issue two launches. With three queries and four blocks at 8,192 tokens the kernels take 0.59 ms against 3.40 ms. The first tile tried, 4,096 elements on one warp, took up to 4.19 ms at 8,192 tokens and one block, slower than the eager form, and the shipped tile is 1,024 elements on four warps.

`torch.compile` of the SwiGLU formula took 273 µs at 1,024 tokens and 3,725 µs at 16,384, slower than the Triton prototype at both. The prototype also held 3.5 GiB of transient memory at 16,384 tokens where the eager module held 6.0 GiB. Both chains pass gate G2, which asks for at least 1.5 times on GPU time or fewer launches.

## The short step is bound by the host, with no single cause

The brief assumed the 1,024-token step waits on the host launching about 40,000 small kernels, and expected 1.25 to 2.2 times there. W3 removed about 6,900 of the 40,398 launches and the step did not change measurably, which made that look wrong. The profile of `1786d904` settles it: the step is bound by the host, the GPU sits idle for about half of it, and no call stalls. The host time is spread over the expert layer, the projections and a dozen chains, so one fused chain moves the step by a few percent and the kit's margin of 4 to 10% at that point hides it.

After W1 the rate at 1k×1 rose in every run, by 1.1%, 2.0%, 4.2% and 5.4% over the base, each inside the margin, and by 15.2% once the convolution was in, outside it. The brief's range still has no measured basis, since two of the larger host costs, the expert layer and the linear projections, are not chains this work can fuse.

This matters for the gain. Of the points both sides fit, two are batch 1 at 1,024 and 2,048 tokens. The others should carry at least 4,096 tokens a step, once the kit has searched the largest batch, which no run has done yet. From that size up the step is bound by the GPU.

## The loss band at 1k×1 can come close

The base is deterministic on this row: its three repeats give identical losses. The kit then judges each step's loss against a flat 5% band. A change that only moves rounding still drifts from the base after the first optimizer step, because Adam's first update is close to a sign of the gradient, and elements near zero flip.

At 1k×1 the largest gap from step 3 on was at step 4 in both runs read step by step: 4.16% with W1, and 4.10% with W1 and W3. At 8k×1 the largest was 0.57%. With W2 the largest gap at 1k×1 was 1.32%, at step 13, and 0.21% at 8k×1. With the block residual it was 1.49% and 0.30%, and with all seven 1.63% and 0.28%. Each change re-rolls the drift, so a margin under one percentage point can come back. The row has no `loss_band_floor` in `rows.yaml`, and the kit's doc says its constants were fitted on other rows.

## Corrections to the brief

1. W1 goes through Liger's kernel, as above, and needs no sensitive path.
2. After W1 alone a 32k row does not fit. It fits after W4b.
3. A memory-only change scores exactly 1.000 on this row, and Inkling 2 has no row for `other`.
4. The short-row step is bound by the host but by no single chain, so the brief's 1.25 to 2.2 times at 1k×1 has no measured basis. All seven changes give 1.152 there.
5. The softcapped SwiGLU does not run in the Liger spec's `glu_mlp` role. Halo's expert layer runs it, so W2 belongs in `halo/kernels/fused_glu.py` and in `halo/distributed/expert_parallel/families/inkling2.py`.
6. The block residual, which the brief does not list, was the largest chain of small operators. The brief's W4a and W4c became one change, the message gate's two kernels.
7. Halo's competition branch moved 16 commits past the first base, and on Inkling a model message's thinking and tool calls now train with its answer. Numbers from 1 December are a profile of the old base.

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

All of it needs the Modal credits.

1. The brief's subset run for gate G3, at 1k×1, 4k×1, 8k×1 and 8k×max with 3 repeats. It is the first run with a largest-batch point and with the middle of the sweep.
2. A decision on further kernels, against the size of the change. The profile leaves the L2 clips at about 100 ms of the 2,370 ms step at 8,192 tokens and the attention's output gate at about 47 ms, each one more kernel pair with its tests (estimate: 3 to 5% together at long rows).
3. The attention kernel's tiles. It is the largest item left, and its backward tiles were set for SM100's shared memory. Whether other tiles are faster on the H200 is unmeasured.
4. The code freeze and the full 12-point run, which alone prints the result block for the manifest. The manifest's `run.command` is one `compare.py measure` at one point, which the judges rerun inside 30 minutes.

W6, the launch counter as a test, is not built. The checkpointed-step test counts kernel calls and compiles on the tiny model, which covers the regression W6 was meant to catch.

## Caveats

- Each kit run is 3 repeats on a rented node, and the two points measured are 2 of the row's 12. The gain over the row is not known.
- The W1 run recorded its head as modified, because Modal's mount leaves out two symlinks of the checkout. The later runs restore them and record a clean head.
- The fit tests, the microbenchmarks, the profile and the gate-only launches ran once each.
- The kit run of all seven measured `da24b794`. The docs commit after it changes no code.
- In Modal's sandbox Halo's multi-rank CPU tests fail on the unmodified base. `tests/cpu/conventions`, `tests/cpu/models`, `tests/cpu/model_loading` and `tests/cpu/kernels` fail the same tests on the base and on the head: 42 in the conventions, and 13 in the other three. The rest of the CPU suite was not rerun after the kernels.
- The three kernels have no switch that turns them off, unlike the fused GLU's `HALO_FUSED_GLU`.
- Shares in the last profile section come from the base of 1 December, before the merge.

## Spend

About $18 on 2 December (estimate: 210 minutes of H200 at $4.54 an hour, plus L4 and CPU runs), and about $28 of the $30 balance in all (estimate). Modal's dashboard has the exact figure.

## Files

- `w1-fused-loss/`, `w3-unweighted-norm/`, `w4b-message-read/`, `w2-softcapped-swiglu/`: the kit's `result.json` of each run, and per-step recordings of the first two.
- `w8-block-residual/`: the kit's `result.json` with the block residual, the tile sweep and the two later runs of the residual bench.
- `w9-message-gate-short-convolution/`: the kit's `result.json` with all seven changes, and the last line of each gate-only launch.
- `profile-head-1786d904/`: the analysis of the two profiled launches and their launch records, produced by `mini_profile/modal_app.py` and `mini_profile/trace_analysis.py`.
- `fit-32k-16k-head-c409ad68.json`, `fit-32k-head-1786d904.json` and `fit-32k-head-d51fd112.json`: the fit launches before W2, after it and with the block residual.
- `microbench-swiglu-norm-h200.json` and `microbench-swiglu-norm-h200-with-halo-kernel.json`: the microbenchmark's two runs, produced by `mini_profile/microbench.py`.
- `wall-sampler/`: the two wall-time samples, produced by `mini_profile/wall_sampler.py`. The base's caught kernels still compiling and describes no steady step.
