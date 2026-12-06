# Where Inkling-2-Mini's SFT step goes on one H200

`opt-inkling` has substance, though the gain is spread thin. At 1,024 tokens the GPU sits idle for about half of every step while the host launches 40,398 kernels that average 7 microseconds each. No single component holds that time, so winning it back means fusing several chains of small operators, which is a larger diff than the judges like.

Numbers marked (est.) are my estimates. Everything else was measured on 2026-12-01.

## What ran

| | |
|---|---|
| Workload | reference row `inkling2-mini-sft-lora-1gpu`, batch 1, LoRA r16 on attention, reentrant gradient checkpointing |
| GPU | one NVIDIA H200, 143,771 MiB, driver 620.70.06, on Modal |
| Host | 8 CPUs reserved of 24 visible; the CPU model was not readable in the container |
| Image | `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (torch 2.11.0+cu130, transformers 5.24.1) |
| Halo | every file under `halo/` at `base_commit` 37fee13f is byte-identical to the image's, checked in the container |
| Tooling commit | 30a09a33, with the analysers now in `competition/mini_profile/` |

The baseline is the kit's own `compare.py measure`. The profiled launches use a scratch copy of the row's config with the profiler flags appended. No Halo source, kit file, row config or data was changed.

## Verdict against the thresholds

| Threshold | Result at 1,024 tokens | Result at 2,048 tokens |
|---|---|---|
| GPU idle at least 30% of the step | 47% by `nvidia-smi`, 52% by the trace: **met** | 12% and 18%: not met |
| Pass-invariant repeated work at least 15% | under 1% of the step: not met | not met |
| One non-kernel component at least 25% | none: optimizer 3%, other host work 3%, data loading 0% | the same |
| Thin: at least 80% in large GEMM or attention kernels | 35% of GPU time, 17% of the step: not thin | 33% of GPU time |

So the profile shows real headroom by your rule, on the idle test at 1,024 tokens alone. I think that rule is right for the short points and too generous as a reading of the whole sweep. From 4,096 tokens up the GPU is the limit, and there the cost is the same small operators seen as memory passes instead of launches.

## 1. Baseline

Steady state is steps 6 to 25 of a 25-step launch, 20 steps.

| Tokens | Median step | Spread (min to max, standard deviation) | Tokens per second | Peak allocated |
|---|---|---|---|---|
| 1,024 | 0.988 s | 0.952 to 1.008 s, 0.013 s | 1,038 | 53.63 GiB |
| 2,048 | 0.973 s | 0.967 to 0.977 s, 0.002 s | 2,106 | 58.00 GiB |

The other launch at 1,024 tokens, the cold one, gave a median of 0.989 s, within 0.2% of this. Doubling the row leaves the step time unchanged, which is the signature of a step bound by the host.

Cold start, reported apart from the steady state:

| Launch | Time to the end of step 1 | Step 1 alone |
|---|---|---|
| First in a fresh container, 1,024 tokens | 99.0 s | 45.1 s |
| Second, 1,024 tokens | 54.0 s | 8.7 s |
| First at 2,048 tokens | 66.4 s | 19.7 s |

Halo's efficiency metrics logged an MFU of 18.5% at 1,024 tokens, on a step of 1.16 s.

## 2. Where the step goes

These shares are of host wall time in three profiled steps. They add up to 100%.

| Phase | Share of host wall time | Share of GPU kernel time |
|---|---|---|
| Forward | 29.9% | 28.5% |
| Checkpoint recompute | 34.8% | 26.1% |
| Backward inside the layers | 27.8% | 41.9% |
| Backward outside the layers | 0.9% | 2.5% |
| Autograd engine between nodes | 0.2% | |
| Optimizer | 3.0% | 0.9% |
| Data loading and collation | 0.0% | |
| Other host work, logging included | 3.4% | 0.2% |

The shares at 2,048 tokens match these to within 0.2 points on the host side.

## 3. Inside the model

GPU time per step, summed over the 48 layer calls and their recompute and backward.

| Component | GPU at 1,024 | Share | Added by 1,024 more tokens | Kernel launches |
|---|---|---|---|---|
| Backward of the layers' small operators | 130.2 ms | 27.8% | 105.9 ms | 16,610 |
| Expert GEMMs | 105.6 ms | 22.5% | 35.2 ms | 576 |
| Attention kernel | 57.7 ms | 12.3% | 62.6 ms | 336 |
| Attention projections, clips, convolutions and bias | 40.0 ms | 8.5% | 27.4 ms | 8,550 |
| Expert routing, activation and combine | 38.7 ms | 8.3% | 29.3 ms | 2,976 |
| Message read and gates | 30.7 ms | 6.5% | 21.4 ms | 5,496 |
| Block residual | 26.2 ms | 5.6% | 23.7 ms | 2,308 |
| Backward outside the layers | 11.6 ms | 2.5% | 11.5 ms | 566 |
| Head and loss | 5.3 ms | 1.1% | 5.2 ms | 19 |
| Layer convolutions | 5.0 ms | 1.1% | 4.3 ms | 960 |
| LoRA adapters | 4.4 ms | 0.9% | 0.6 ms | 1,056 |
| Optimizer | 4.0 ms | 0.9% | 0.0 ms | 720 |
| Norms, layer glue and the rest | 9.5 ms | 2.0% | 6.3 ms | 1,640 |
| Total | 468.8 ms | 100% | 333.4 ms | 41,813 |

The expert GEMMs take 0.37 ms a call and grow by a third when the row doubles, so they are bound by reading the expert weights and not by the tokens. The first row is the backward of every small operator in the layers. That table could not assign it to a module, because autograd nodes carry no module name.

A second pass over the same traces, on 2 December, follows the profiler's link from each autograd node to the forward operator that built it, and charges the node's kernels to that operator's module. All but 0.3 ms of the backward's GPU time resolves. With the backward assigned, each component's GPU time covers its forward, its recompute and its backward:

| Component | GPU at 1,024 | Share | Added by 1,024 more tokens | Share of the added time |
|---|---|---|---|---|
| Expert GEMMs | 105.6 ms | 22.5% | 35.2 ms | 10.6% |
| Attention projections, clips, convolutions and bias | 78.1 ms | 16.7% | 54.5 ms | 16.3% |
| Block residual | 65.7 ms | 14.0% | 59.2 ms | 17.7% |
| Expert routing, activation and combine | 61.5 ms | 13.1% | 48.8 ms | 14.6% |
| Message read and gates | 59.1 ms | 12.6% | 45.0 ms | 13.5% |
| Attention kernel | 57.7 ms | 12.3% | 62.6 ms | 18.8% |
| Head and loss | 10.0 ms | 2.1% | 10.4 ms | 3.1% |
| Layer convolutions | 8.2 ms | 1.7% | 6.8 ms | 2.0% |
| LoRA adapters, optimizer, norms, glue and the rest | 23.0 ms | 4.9% | 10.9 ms | 3.3% |
| Total | 468.8 ms | 100% | 333.4 ms | 100% |

The block residual is the largest component that is not a matmul or the attention kernel. Three chains inside these components stand out when the module table is read by class:

| Chain | Added by 1,024 more tokens | Share | Of it backward |
|---|---|---|---|
| `Inkling2LoopUnweightedRMSNorm`, in the block residual, the message gates and the message read | 45.9 ms | 13.8% | 29.5 ms |
| The two softcaps of the expert activation | 17.7 ms | 5.3% | 7.2 ms |
| The L2 clips and log scales of the query, key and bias projections | 11.5 ms | 3.4% | 6.5 ms |

The softcap row counts the `Inkling2LoopSoftcap` modules alone. The sigmoid, the products and the casts of the same activation run in the expert layer's own frame, where the trace cannot tell them from routing and combine.

On the host side the profiled self time is led by the attention projections, clips, convolutions and bias (31%), the backward of small operators (30%), expert routing (12%) and the message read and gates (10%).

## 4. GPU idle

| | 1,024 tokens | 2,048 tokens |
|---|---|---|
| GPU busy per step, from kernel times in the trace | 469 ms | 802 ms |
| Idle against the unprofiled step | 52.5% | 17.5% |
| `nvidia-smi` utilization over the steady steps | 52.8% | 88.3% |
| Kernels launched per step | 40,398, plus 1,415 copies and sets | the same |

The two measures of idle agree to within 6 points. The kernels other than the expert GEMMs and the attention kernel number 40,819 a step and average 7.3 microseconds.

Top host frames: `py-spy-diag` could not attach, because Modal's sandbox denies ptrace (`Permission denied (os error 13)`). It also looks for `torchrun` children by default and this row runs under plain `python`, so it needed its `--pid` flag. The frames below come from the torch profiler's Python stacks instead, as self time in a profiled step.

| Frame | Calls per step | Self time, profiled |
|---|---|---|
| `Inkling2LoopSlidingAttention.forward` | 80 | 413 ms |
| `Inkling2LoopSlidingLoopDecoderLayer.forward` | 60 | 357 ms |
| `torch.nn.functional.linear` | 2,337 | 192 ms |
| `Tensor.float` | 4,854 | 126 ms |
| `Tensor.to` | 4,372 | 110 ms |

A step makes 6,265 module calls and 9,226 dtype casts. The casts alone launch 8,368 copy kernels, a fifth of all launches.

## 5. Loop-invariant work

Nothing here comes near the 15% threshold.

| Work | Depends on | Calls per step | Cost |
|---|---|---|---|
| `scale.float()` in the L2 clips | weights | 246 | not timed apart |
| `query.float()` in the block residual and the message read | weights | 215 | not timed apart |
| Router `weight.float()` | weights | 96 | not timed apart |
| Position log-scale | positions | 86 | 1.6 ms GPU, 580 launches |
| Message read's concatenation and norm of the previous pass's states | the previous pass, identical for all 12 looped layers | 24 | within 5.6 ms GPU, 312 launches |

The first four are weight-only or position-only and together stay under about 2,000 launches and 1% of GPU time (est.). The last depends on activations, so it is outside your definition, but it repeats the same input 12 times a pass. It runs outside the checkpointed layers, so it is not recomputed. The attention kernel's block masks and the convolutions' document taps are already cached on `position_ids`.

## 6. Memory

The peak is in the head. The allocation that sets it is the softcap on the logits (`Inkling2LoopSoftcap.forward`), and at 32,768 tokens the run dies one line earlier, in `lm_head(hidden_states).float()`, asking for 24.4 GiB.

Peak memory rises by 4.27 GiB per 1,000 tokens between every pair of lengths measured. The snapshot accounts for 3.34 GiB of that:

| Live at the peak, per 1,000 tokens | GiB | Share of the 4.27 |
|---|---|---|
| Three fp32 tensors the size of the logits (the cast and two in the softcap) | 2.24 | 52% |
| Message-read tensors of the two later passes | 0.67 | 16% |
| Unweighted RMS norm outputs | 0.27 | 6% |
| Other recorded blocks | 0.17 | 4% |
| Allocated before the recording began | 0.93 | 22% |

Stored checkpoint inputs, live expert activations and attention do not appear among the recorded blocks at the peak. The unrecorded 0.93 GiB includes the bf16 logits, which are 0.37 GiB per 1,000 tokens by their shape.

## 7. Sweep reach at batch 1

| Tokens | Outcome | Peak allocated | Step time |
|---|---|---|---|
| 1,024 | fits | 53.6 GiB | 0.99 s |
| 2,048 | fits | 58.0 GiB | 0.97 s |
| 4,096 | fits | 66.7 GiB | 1.54 s |
| 8,192 | fits | 84.2 GiB | 2.98 s |
| 16,384 | fits | 119.2 GiB | 6.26 s |
| 32,768 | does not fit | out of memory at 128 GiB in use | |

The step times from 4,096 tokens up are one step each from a two-step fit test, so they show the trend and no more.

## The three most promising optimizations

| | Fuse the small-operator chains | Chunk the head, softcap and loss | Read the messages once per pass |
|---|---|---|---|
| What | One kernel per direction for the unweighted RMS norm, the L2 clips, the message gate and the block residual | Compute the softcapped logits and the loss in chunks, never holding a full fp32 copy | Normalize the previous pass's states once and read all 12 layers' messages from it |
| Evidence | 40,398 launches a step, 52% GPU idle at 1,024 tokens, and these chains hold about 12,000 launches before their backward | The peak is in the head, and 2.24 of 4.27 GiB per 1,000 tokens are fp32 logit copies | 24 calls a step on identical inputs within a pass, and 0.67 GiB per 1,000 tokens live at the peak |
| Effect at 1,024 tokens | 1.4 to 1.7 times faster (est.), if host time follows the launch count | no speed change, head and loss are 1% of GPU time | under 1% faster (est.) |
| Effect at 32,768 tokens | about 1.15 times faster where it fits (est.) | the point fits an H200 at about 116 GiB (est.), where the base cannot run, unless another moment of the step then sets the peak | about 6 GiB less (est.) |
| Families helped | Inkling-2-Mini and Inkling-2-Small, the gate Mini alone | every family whose head has a transform: both Inkling 2 models and Gemma 4 at least | Inkling-2-Mini |
| Diff | large: four kernels with their backwards, warm-up and tests | medium, if it reuses the chunked sweep offline GRPO has | about 20 lines |
| Risk to loss parity | moderate: results move at fp32 rounding, inside the kit's bands if correct | low: the sum changes order | none if the operations are unchanged |

They are ranked by expected speed gain. The second is a memory change, and the kit searches the largest batch on the base tree, so it would not raise the judged rate. It suits the `other` category better than `sft-step-time`.

None of these was implemented.

## Caveats

- The phase and component shares come from profiled steps of 2.3 to 3.1 s against 0.99 s unprofiled. The profiler inflates host time, and probably more where operators are small. GPU kernel times are not inflated, which the agreement with `nvidia-smi` supports.
- Host-bound numbers depend on the host. A faster CPU would shrink the idle share at 1,024 tokens, and this one could not be identified.
- The memory snapshot keeps the last 100,000 allocator events, Halo's cap, so it holds the end of the step and not its start.
- Every configuration ran once on one GPU, apart from the 1,024-token baseline, which ran twice.
- The tables keep the 150 largest rows per trace, so sums over module names are slightly low.
- The backward of small operators, 28% of GPU time, is not split by component.

## Files

- `launches.json`: every launch's outcome, step times, losses, memory and `nvidia-smi` utilization.
- `analysis-1024.json` and `analysis-2048.json`: the trace tables, the memory snapshot at its peak and the first rows of the TraceLens workbook that `halo run trace-report` wrote. The tables `backward_by_forward_component` and `backward_by_forward_module` were added on 2 December from the same traces.
- The traces, snapshots and workbooks are on the Modal Volume `confessions` under `/mini-profile/`.
