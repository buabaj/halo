# Fused kernels for Inkling-2-Mini's SFT step, measured over the whole row on one H200

Track `opt-inkling`, category SFT step time, row `inkling2-mini-sft-lora-1gpu`, model `thinkingmachines/Inkling-2-Mini`.

## Decision

The submitted tree gains 1.589 over the row on one H200 against Halo's `competition` tip `70cd62be`, with every check passing on every repeat. The brief's target was 1.31 and its stretch 1.52. A row of 32,768 tokens, which runs out of memory on the base, trains at 3,851.4 tokens a second in 103.3 GiB, and the kit leaves it out of the gain.

The gain is uneven. Batch 1 at 1,024 and 2,048 tokens gains 14.0% and 14.6%, where the step is bound by the host, and every other shape gains between 58.6% and 82.9%.

It came in four full runs, each 12 points at 5 repeats a side:

| Tree | Gain |
|---|---|
| The frozen tree of 4 December, seven changes | 1.421 |
| With kernels for the L2 clips and the attention's output gate | 1.487 |
| With wider attention tiles on Hopper | 1.587 |
| The same tree on Halo's newer tip | 1.589 |

Nine changes fuse chains of small operators and a tenth widens the attention kernel's tiles on Hopper, and each computes the same function as before. The participant approved the account of W2, which touches two paths in `.github/sensitive-paths`, then the tile change and the resolution of the merge's one conflict.

The table sets each change's lines under `halo/` against the gain it brought at 8k×1 on top of the changes above it, measured against the earlier base `6fe2d75d`:

| Change | Lines added | Gain at 8k×1 |
|---|---|---|
| W1, the fused loss | 31 | 1.006, inside the noise |
| W3, the unweighted norm | 37 | 1.089 |
| W4b, the message read | 15 | 1.007, inside the noise |
| W2, the softcapped SwiGLU | 49 | 1.122 |
| Block attention residual | 323 | 1.124 |
| Message gate | 269 | 1.053, from one launch |
| Short convolution | 233 | 1.035, from one launch |
| Off switch | 11 | no change |
| L2 clips and output gate | 359 | 1.066 |
| Attention tiles on Hopper | 20 | 1.119, the ratio of two full runs |
| Per-call checkpointing plan, opt-in | 266 | 1.034, in no scored number |

The diff under `halo/` adds 1,582 lines and removes 122 in 18 files. Later changes rewrote some lines that earlier ones added, so the column sums to more than that. The checkpointing plan is off by default and the kit's config cannot name it, so its 266 lines add size and no scored gain.

The writeup is at https://inkling-mini-faster.lovable.app, and the manifest is marked as the final review.

The sections from [What ran](#what-ran) to [The plan at the freeze](#the-plan-at-the-freeze) describe the frozen tree of 4 December, and [After the unfreeze](#after-the-unfreeze) has everything since.

## What ran

- One NVIDIA H200 on Modal for every kit run, driver 620.70.06, image `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, torch 2.11.0+cu130, transformers 5.24.1, CUDA 13.0. The development runs of 2 December had 8 host CPUs and the profile 24. The subset and full runs of 5 December had 64, the most Modal grants a container.
- Base `6fe2d75d1a099a2a4648d18ea526f0fc8f463ff2`, the tip of Halo's `competition` branch, merged into `work` on 2 December. `base_commit` in the manifest moved to it.
- The full run: the kit's `compare.py run` over all 12 points, 5 repeats a side, 25 steps, seed 42, head `933da664`, launched from a separate clone that nothing edited while it ran. It took 127 launches and 5.2 hours.
- The subset run of the same head at 1k×1, 4k×1, 8k×1 and 8k×max, 3 repeats a side.
- The six development runs of 2 December, at `1024x1` and `8192x1` with 3 repeats a side. A run of two points prints no result block.
- The kit's `compare.py measure` for the fit tests and for the message gate alone, one launch each.
- Kernel tests on one L4 while writing, then on the H200.
- The whole CPU suite on the frozen tree and on the base, in the same image on Modal CPU containers.

## The full run

Rates are tokens per second per GPU, the median of 5 repeats a side. A largest batch is the largest the base fits, which the kit searches with up to 6 launches a length. The loss gap is the head's largest distance from the base at any of the 25 steps, against a band of 5%.

| Point | Base | Head | Speedup | Noise margin | Peak, base → head | Largest loss gap |
|---|---|---|---|---|---|---|
| 1k×1 | 1,061.8 | 1,229.4 | 1.158 | 5.5% | 53.6 → 51.0 GiB | 1.63% |
| 1k×16, the largest batch | 2,704.6 | 4,049.1 | 1.497 | 1.0% | 119.2 → 76.6 GiB | 0.13% |
| 2k×1 | 2,112.7 | 2,419.7 | 1.145 | 1.8% | 58.0 → 52.7 GiB | 0.57% |
| 2k×8, the largest batch | 2,873.6 | 4,436.2 | 1.544 | 1.0% | 119.2 → 76.6 GiB | 0.18% |
| 4k×1 | 2,687.2 | 3,921.9 | 1.460 | 1.0% | 66.7 → 56.1 GiB | 0.34% |
| 4k×5, the largest batch | 2,904.9 | 4,490.5 | 1.546 | 1.0% | 136.6 → 83.4 GiB | 0.33% |
| 8k×1 | 2,745.6 | 4,187.4 | 1.525 | 1.0% | 84.2 → 62.9 GiB | 0.28% |
| 8k×2, the largest batch | 2,821.2 | 4,310.5 | 1.528 | 1.0% | 119.2 → 76.6 GiB | 0.16% |
| 16k×1, also the largest batch | 2,618.1 | 3,848.6 | 1.470 | 1.0% | 119.2 → 76.6 GiB | 0.26% |
| 32k×1 | does not fit | 3,128.2 | not scored | | out of memory → 103.9 GiB | |

The kit's verdict is a pass with a gain of 1.421, and its result block gives a baseline of 2,411.7 and a value of 3,428.0 tokens a second per GPU. The block is in `full-933da664/report.txt`. Every check passed on every repeat: `finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band` and `loss_mean`. Both sides are deterministic on this row, since the five repeats of a side give the same losses at every point.

The base's largest batch came out at 16, 8, 5, 2 and 1 for the lengths from 1,024 to 16,384 tokens, and at 32,768 it does not fit batch 1. The two 16k points are therefore one shape and the two 32k points another, so the row's 12 points are 10 shapes. At 4,096 tokens the base holds batch 5 at 136.6 GiB of the card's 139.8, in the probe and in all five repeats, and a rerun on another card could find batch 4 there.

The head reaches the end of its first step between 5.3 s earlier and 1.4 s later than the base, so the kernels' warm-ups do not show in the time to the first step.

The subset run gave 1.127 at 1k×1, 1.502 at 4k×1, 1.523 at 8k×1 and 1.528 at 8k×2, with every check passed. Its base read 1,151.9 tokens a second at 1k×1 where the full run's read 1,061.8 in another container, which is the spread a short, host-bound row shows from one rented node to the next. The other three points agree with the full run to within 3%.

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

The table below sets each change's size against what it bought. Lines are the added lines of a change that survive in the frozen diff, which sum to the 963, and gains come from the development runs, each change on top of those above it.

| Change | Lines added in `halo/` | Gain at 8k×1 | 8k peak after it |
|---|---|---|---|
| W1, the fused loss | 31 | 1.006, inside the noise | 72.4 GiB, from 84.2 |
| W3, the unweighted norm | 37 | 1.089 | 72.4 GiB |
| W4b, the message read | 15 | 1.007, inside the noise | 66.2 GiB |
| W2, the softcapped SwiGLU | 49 | 1.122 | 64.3 GiB |
| Block attention residual | 323 | 1.124 | 63.2 GiB |
| Message gate | 269 | 1.053, from one launch | not measured |
| Short convolution | 233 | 1.035, from one launch | 62.9 GiB |
| The dispatch test the three kernels share | 6 | | |

W3 and W2 are the cheapest gains, 8.9% and 12.2% for 37 and 49 lines, and the message gate is the dearest. The gate and the convolution together are 502 lines for 1.098 at 8k×1 and for the whole move at 1k×1, from inside the noise to 1.152. W1 and W4b buy memory, and together they take 18 GiB off the 8k peak. Each gain is the ratio of two kit runs that each measured its own base, with margins at 8k between 1.5% and 8.1%.

W1 does not follow the brief's route. The brief sent SFT through `chunked_head_logprobs`, which computes logits in fp32. Halo already carried Liger's fused linear cross-entropy with a softcap and a vocabulary cut for context parallelism, and its kernel reads the same bf16 logits the head produces. W1 lifts the refusal in the SFT forward and declares the head on both Inkling 2 specs, with the fused loss as their default.

## Development runs, change by change

Rates are tokens per second per GPU, the median of 3 repeats, from the runs of 2 December on 8 host CPUs. The changes are cumulative.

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

| Row, batch 1 | Base | W1, W3 and W4b | With W2 | With the block residual | Frozen tree, full run |
|---|---|---|---|---|---|
| 1,024 tokens | 53.6 GiB | 51.4 GiB | 51.1 GiB | 51.0 GiB | 51.0 GiB |
| 8,192 tokens | 84.2 GiB | 66.2 GiB | 64.3 GiB | 63.2 GiB | 62.9 GiB |
| 16,384 tokens | 119.2 GiB | 83.2 GiB | not measured | not measured | 76.6 GiB |
| 32,768 tokens | out of memory | 117.2 GiB, 2,458.5 tokens/s | 109.4 GiB, 2,690.8 tokens/s | 105.2 GiB, 2,931.9 tokens/s | 103.9 GiB, 3,128.2 tokens/s |

From 1,024 to 32,768 tokens the frozen tree's peak grows 1.67 GiB per 1,000 tokens, against 4.27 GiB on the base from 1,024 to 16,384. The brief's target was 2.0 GiB or less per 1,000 tokens, which the growth meets. The whole peak divided by the tokens is 3.2 GiB per 1,000 at 32,768, because a row of 1,024 tokens already peaks at 51.0 GiB.

After W1 alone, 32,768 tokens still ran out of memory, inside the expert activation, and the brief's estimate that W1 would make it fit was wrong. W4b removed a further 6.2 GiB at 8,192 tokens, which is what brought 32k under the card's 139.8 GiB.

The kit does not reward any of this. It reports peak memory and never scores it, it searches the largest batch on the base alone, and a point only the head fits stays out of the gain, as the 32k point did in the full run. The README at the tip also lists the `other` category on Inkling 2 among the changes no row measures.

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

All three compute in fp32 and round once at the store, as the eager forms do, and no program shares an output with another, so a run repeats bit for bit. They run outside autocast only, and `HALO_INKLING2_KERNELS=0` sends all three back to their eager forms.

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

The block residual at Mini's width, one query, bf16 blocks and an fp32 partial state, from `competition/mini_profile/residual_bench.py`:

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

The full run shows the same split. Batch 1 at 1,024 and 2,048 tokens gains 15.8% and 14.5%, and the seven shapes that carry 4,096 tokens a step or more gain between 46.0% and 54.6%.

## The loss band at 1k×1 can come close

The base is deterministic on this row: its three repeats give identical losses. The kit then judges each step's loss against a flat 5% band. A change that only moves rounding still drifts from the base after the first optimizer step, because Adam's first update is close to a sign of the gradient, and elements near zero flip.

At 1k×1 the largest gap from step 3 on was at step 4 in both runs read step by step: 4.16% with W1, and 4.10% with W1 and W3. At 8k×1 the largest was 0.57%. With W2 the largest gap at 1k×1 was 1.32%, at step 13, and 0.21% at 8k×1. With the block residual it was 1.49% and 0.30%, and with all seven 1.63% and 0.28%. Each change re-rolls the drift, so a margin under one percentage point can come back. The row has no `loss_band_floor` in `rows.yaml`, and the kit's doc says its constants were fitted on other rows. In the full run the largest gap was again 1.63%, at step 13 of 1k×1 in all five repeats, and at most 0.57% at any other point.

## Corrections to the brief

1. W1 goes through Liger's kernel, as above, and needs no sensitive path.
2. After W1 alone a 32k row does not fit. It fits after W4b.
3. A memory-only change scores exactly 1.000 on this row, and Inkling 2 has no row for `other`.
4. The short-row step is bound by the host but by no single chain, so the brief's 1.25 to 2.2 times at 1k×1 has no measured basis. The frozen tree gives 1.158 there in the full run.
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

## The plan at the freeze

This was the plan on 4 December, with the kernels frozen and the submission left to write, and [After the unfreeze](#after-the-unfreeze) says what became of it.

1. The manifest: `run.command`, one `compare.py measure` at one point that the judges rerun inside 30 minutes, the `result` block from `full-933da664/report.txt`, and `builds_on`.
2. `SUBMISSION.md` and the writeup.
3. A decision on what of `confessions/` and `mini_profile/` stays in the submitted diff.

Three candidates were left out. Kernels for the L2 clips and the attention's output gate would take about 100 ms and 47 ms of the 2,370 ms step the profile saw at 8,192 tokens (estimate: 3 to 5% together at long rows, for two more kernel files). Other tiles for the attention kernel, whose backward tiles were set for SM100's shared memory, are unmeasured on the H200. The brief's W5, W7 and S1 are not built.

W6, the launch counter as a test, is not built either. The checkpointed-step test counts kernel calls and compiles on the tiny model, which covers the regression W6 was meant to catch.

## After the unfreeze

The participant unfroze the tree on 5 December. The frozen tree is the tag `tight-loop-fallback`, and the work below sits on the branch `tight-loop-unfrozen`. The sections above describe the frozen tree.

`HALO_INKLING2_KERNELS=0` keeps the family's kernels on their eager forms. With the switch on, the step-1 loss at 1k×1, 8k×1 and 8k×2 equals the frozen tree's to the bit.

A profile of the frozen tree at 8,192 tokens put the three L2 clips of an attention call at 104.0 ms and the output gate at 102.4 ms of the step's 1,914 ms of GPU time, 5.4% and 5.3%. The attention kernel took 35.5% and the checkpoint recompute 24.9%. At 1,024 tokens the GPU sat idle for 84% of the wall time.

Two more kernel pairs followed, `halo/kernels/l2_clip.py` and `halo/kernels/sigmoid_gate.py`, 248 lines with their patch in the family module. The subset run of that tree passes every check:

| Point | Frozen tree | With the clip and gate kernels |
|---|---|---|
| 1k×1 | 1.127 | 1.161 |
| 4k×1 | 1.502 | 1.508 |
| 8k×1 | 1.523 | 1.628 |
| 8k×2 | 1.528 | 1.631 |
| Gain over the four | 1.409 | 1.468 |

Both runs are 3 repeats a side on one H200, in different containers. The step-1 loss at 1k×1 moved from 1.27988 to 1.28458, inside a band that ends at 1.28710, so a further change that moves it up by 0.2% fails that check.

The full run of that tree, all 12 points at 5 repeats a side on one H200 with 64 host cores, passes every check on every repeat. It gains 1.487 over the 9 shapes both sides fit, against the frozen tree's 1.421:

| Point | Frozen tree | With the clip and gate kernels |
|---|---|---|
| 1k×1 | 1.158 | 1.156 |
| 1k×16 | 1.497 | 1.588 |
| 2k×1 | 1.145 | 1.150 |
| 2k×8 | 1.544 | 1.645 |
| 4k×1 | 1.460 | 1.511 |
| 4k×5 | 1.546 | 1.649 |
| 8k×1 | 1.525 | 1.625 |
| 8k×2 | 1.528 | 1.627 |
| 16k×1 | 1.470 | 1.553 |

A row of 32,768 tokens trains at 3,265.3 tokens a second in 103.3 GiB. The manifest's reproduce command ran on this tree from fresh clones of both commits: 250 s on the change with an empty cache, 197 s on the base, with the same batch digests.

`confessions/`, the folder of the project this one replaced, is out of the tree, and `mini_profile/` sits under `competition/`.

`gradient_checkpointing_plan: auto` now plans a looped model per layer call, where it refused Mini before. It reads what each of the 48 layer calls leaves allocated in the second step and runs the smallest without a checkpoint while the predicted peak stays one call under its limit, which `gradient_checkpointing_plan_peak_gib` caps. It stays off by default, and the kit's config does not name it, so it is in no scored number. With the ceiling at the base's peak, 2 launches a side on one H200:

| Point | Fully checkpointed | Planned | Planned peak | Base peak |
|---|---|---|---|---|
| 1k×1 | 1,346 and 1,330 tokens/s | 1,327 and 1,337 | 53.06 GiB | 53.63 GiB |
| 8k×1 | 4,436 and 4,436 | 4,586 and 4,592 | 79.56 GiB | 84.21 GiB |
| 8k×2 | 4,579 and 4,579 | 4,709 and 4,712 | 105.52 GiB | 119.16 GiB |

The plan gains 3.4% and 2.9% at 8,192 tokens and nothing at 1,024. Its losses equal full checkpointing's through step 3 and differ after it by at most 2.29% at 1k×1 and 0.20% at 8,192 tokens.

A microbenchmark swept the attention kernel's tiles on the H200. The shipped tiles take 887 ms of a step's attention calls at 8,192 tokens, and the best choice, backward tiles `BLOCK_N1` and `BLOCK_M2` at 128 with forward tiles of 128 by 32, takes 680 ms. The same backward tiles run 28% slower than the shipped ones on a B200, so a change would be per architecture. The participant approved the change for Hopper alone, and `_SM90_KERNEL_OPTIONS` carries it while every other architecture keeps the shipped tiles.

With the tiles the full run, again 12 points at 5 repeats on one H200, passes every check and gains 1.587, and the subset gains 1.570:

| Point | Before the tiles | With them |
|---|---|---|
| 1k×1 | 1.156 | 1.136 |
| 1k×16 | 1.588 | 1.648 |
| 2k×1 | 1.150 | 1.152 |
| 2k×8 | 1.645 | 1.761 |
| 4k×1 | 1.511 | 1.578 |
| 4k×5 | 1.649 | 1.798 |
| 8k×1 | 1.625 | 1.818 |
| 8k×2 | 1.627 | 1.828 |
| 16k×1 | 1.553 | 1.786 |

A row of 32,768 tokens now trains at 3,847.2 tokens a second. The step-1 loss at 1k×1 is 1.28219, which leaves 0.38% under the band's edge.

On one B200 in the Blackwell image the three kernel test files pass at `34c214f7`, and one cold launch at 8k×1 measured 5,777.2 tokens a second at a 62.9 GiB peak.

Halo's `competition` branch had moved 88 commits past the base, two of them commits of 2 December that tighten the kit's checks. The branch merged its tip `70cd62be` on 6 December and `base_commit` moved to it. One file conflicted, `halo/distributed/expert_parallel/families/inkling2.py`, where Halo moved the frozen-bank code into a mixin and dropped an import beside the one W2 added. The participant approved the resolution, which keeps W2's import and takes the rest from Halo.

Against the new base the full run, 12 points at 5 repeats on one H200 from head `0a691130`, passes every check and gains 1.589, and the subset gains 1.578:

| Point | Base | Head | Speedup | Speedup on the earlier base |
|---|---|---|---|---|
| 1k×1 | 1,077.7 | 1,228.3 | 1.140 | 1.136 |
| 1k×16 | 2,706.8 | 4,462.1 | 1.648 | 1.648 |
| 2k×1 | 2,106.0 | 2,413.1 | 1.146 | 1.152 |
| 2k×8 | 2,875.7 | 5,072.5 | 1.764 | 1.761 |
| 4k×1 | 2,682.3 | 4,253.9 | 1.586 | 1.578 |
| 4k×5 | 2,906.8 | 5,230.0 | 1.799 | 1.798 |
| 8k×1 | 2,749.5 | 5,009.2 | 1.822 | 1.818 |
| 8k×2 | 2,826.6 | 5,169.0 | 1.829 | 1.828 |
| 16k×1 | 2,619.7 | 4,681.9 | 1.787 | 1.786 |

A row of 32,768 tokens trains at 3,851.4 tokens a second in 103.3 GiB. The step-1 loss at 1k×1 is still 1.28219, and the diff under `halo/` is the same 1,582 added lines. The manifest's `result` block is this run's. Its reproduce command took 243 s on the merged tree from an empty cache and 201 s on the base, and both printed the same batch digests.

On the merged tree the four kernel test files and the attention test pass on an H200 and on a B200. On an L4 the kernel files pass, and the attention test fails two checks that fail the same way on Halo's tip, because the card lacks the memory and the shared memory per block they need.

The CPU tier ran again on the merged tree in the nine directories nearest the change, which hold all of its tests. The kernel, callback, config and benchmark tests pass 3,255 and fail 4 on the head, in the scripts' help test and in one test of the kit's compare script, and they fail the same way on Halo's tip without the change. The model and convention tests pass 3,462 and fail 6, five in the Gloo harness test and one in the host peak memory test, all among the 51 that failed on both sides of the frozen tree.

The model loading, checkpoint and parallelism tests, 378 files, ran on the head and on the new base. The head passes 8,519 and the base 8,503, and each side skips 247. The same 2 fail on both in the checkpoint preflight test, so no test changes outcome. The head has 18 tests the base lacks, all added with the changes, and the base has the 2 fused loss refusals W1 replaced. The tier's other directories did not run again on the merged tree.

On one B200 in the Blackwell image the kit's subset ran against the new base from head `c64667df`, four points at 3 repeats a side with 32 host cores. Every check passes and the four points gain 1.463, against 1.578 for the same four on the H200:

| Point | Base | Head | Speedup | Peak GiB, base/head |
|---|---|---|---|---|
| 1k×1 | 1,398.7 | 1,571.4 | 1.123 | 53.6/50.9 |
| 4k×1 | 3,785.7 | 5,530.0 | 1.461 | 66.7/56.0 |
| 8k×1 | 3,835.7 | 6,373.4 | 1.662 | 84.2/62.7 |
| 8k×2 | 3,884.2 | 6,526.7 | 1.680 | 119.1/76.2 |

The step-1 loss at 1k×1 is 1.28544 there in a band that ends at 1.28867, which leaves 0.25%. Blackwell keeps the shipped attention tiles, so the Hopper tiles add nothing on that card.

## The whole CPU suite

All 1,271 test files of the CPU tier ran on the frozen tree and on the base. The head passes 24,238 tests and the base 24,207, each side skips 1,270, and the same 51 fail on both, so no test changes outcome. The head has 34 tests the base lacks, all added with the changes and all passing. The base has 3 the head lacks: two asserted that the fused loss refuses a softcapped head and a vocabulary cut, which W1 replaced with tests that it scores them, and one was renamed.

None of the 51 is an Inkling 2 test. 22 need a Qwen tokenizer the container's cache does not hold, 8 are in the mixed image rows test, 5 in the Gloo harness test, and the other 16 are spread over 12 files.

The suite took three passes. Modal's sandbox starts the ephemeral ports at 16000, which leaves the pool the multi-process tests draw their ports from empty, so 1,347 tests failed on both sides before they ran, and the 150 files that hold them ran again with the range moved. Two of the first pass's 24 shards ran past the container's time limit and ran again in smaller pieces. `cpu-suite-905de42f/summary.json` has the totals and the 51 tests with their messages.

## Caveats

- The full run is 5 repeats a side on one rented node, and nobody else has rerun it. The development runs are 3 repeats each at 2 of the row's points, in other containers.
- The W1 run recorded its head as modified, because Modal's mount leaves out two symlinks of the checkout. The later runs restore them and record a clean head.
- The fit tests, the microbenchmarks, the profile and the gate-only launches ran once each.
- The frozen tree's full run measured `933da664`. `halo/` and `tests/` are the same there as at `12adbcb2`, where the kernels were frozen, and the commits after it add result files and this report.
- On a B200 the kit ran four of the row's points at 3 repeats a side, and the other points are unmeasured on Blackwell.
- At 4,096 tokens the base's largest batch sits 3.2 GiB under the card's limit, so a rerun could measure that point at batch 4.
- Shares in the last profile section come from the base of 1 December, before the merge.

## Spend

About $28 through 2 December, and about $72 on 4 and 5 December: $22 for the CPU suite, $8 for the subset run and $42 for the full run. The work after the unfreeze came to about $34 on 5 and 6 December, the subset run's $8 included, the second full run to about $42, the tile change's checks, subset and full run to about $55, and the merge of the new base with its tests, subset and full run to about $91. All of these are estimates from Modal's list prices, about $8 an hour for an H200 with 64 cores and about $0.63 an hour for a CPU container with 8 cores, and they sum to about $322. Modal's billing summary for December read $303.60 on 7 December before the B200 subset and $310.64 after it.

## Files

- `full-933da664/`: the full run's `result.json`, its console and `report.txt`, the kit's table and result block.
- `subset-933da664/`: the subset run's `result.json` and console.
- `subset-0ef0503c/`: the same for the tree with the clip and gate kernels.
- `full-6699c2f2/`: the full run of that tree.
- `subset-1cab1897/` and `full-1cab1897/`: the subset and full runs with the Hopper tiles.
- `subset-b200-c64667df/`: the subset run on one B200 against the new base.
- `subset-0a691130/` and `full-0a691130/`: the subset and full runs against the new base, the second the source of the manifest's `result` block.
- `w7-per-call-plan/` and `w10-l2-clip-output-gate/`: the planned and fully checkpointed launches at three shapes, before and after the clip and gate kernels, produced by `competition/mini_profile/plan_measure.sh`.
- `profile-head-933da664/`: the frozen tree's profile.
- `attention-tiles/`: the tile sweep on the H200 and four choices on a B200, produced by `competition/mini_profile/flex_tile_sweep.py`.
- `blackwell-b200-34c214f7.txt`: the Blackwell run.
- `cpu-suite-905de42f/summary.json`: the CPU suite's totals on both sides, the tests only one side has and the 51 that fail on both.
- `w1-fused-loss/`, `w3-unweighted-norm/`, `w4b-message-read/`, `w2-softcapped-swiglu/`: the kit's `result.json` of each run, and per-step recordings of the first two.
- `w8-block-residual/`: the kit's `result.json` with the block residual, the tile sweep and the two later runs of the residual bench.
- `w9-message-gate-short-convolution/`: the kit's `result.json` with all seven changes, and the last line of each gate-only launch.
- `profile-head-1786d904/`: the analysis of the two profiled launches and their launch records, produced by `competition/mini_profile/modal_app.py` and `competition/mini_profile/trace_analysis.py`.
- `fit-32k-16k-head-c409ad68.json`, `fit-32k-head-1786d904.json` and `fit-32k-head-d51fd112.json`: the fit launches before W2, after it and with the block residual.
- `microbench-swiglu-norm-h200.json` and `microbench-swiglu-norm-h200-with-halo-kernel.json`: the microbenchmark's two runs, produced by `competition/mini_profile/microbench.py`.
- `wall-sampler/`: the two wall-time samples, produced by `competition/mini_profile/wall_sampler.py`. The base's caught kernels still compiling and describes no steady step.
