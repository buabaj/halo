# Submission

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): inkling2-mini-sft-lora-1gpu
- Best-use tracks: none
- Team lead: @buabaj
- Branch of the public fork that holds the final code: tight-loop-unfrozen

## What changed and why

Inkling-2-Mini's SFT step spends much of its time in chains of small elementwise operators that cast to fp32 and back, and they run 48 times a forward because layers 6 to 17 loop three times. Nine changes fuse those chains, and each computes the same function as before. Four lean on code Halo already had, which are Liger's fused loss for the softcapped head, torch's fused RMS norm, Halo's fused GLU kernel pair for the softcapped SwiGLU, and one stacked read of Mini's previous pass. Five are new Triton kernel pairs under `halo/kernels/`, and `HALO_INKLING2_KERNELS=0` turns them off. The diff also holds a per-call plan for `gradient_checkpointing_plan: auto`, off by default and in no number below.

## Result

The geometric mean over the row's points goes from 2,411.3 to 3,585.1 tokens/s/GPU, a gain of 1.4868 over the 9 shapes both commits fit. That is one H200, seed 42, 25 steps, 5 interleaved repeats a side, with every check passing on every repeat.

| Point | Base | Change | Peak GiB, base/change |
|---|---|---|---|
| seq 1k, batch 1 | 1,064.6 | 1,230.4 | 53.6/51.0 |
| seq 1k, batch 16 | 2,703.4 | 4,291.7 | 119.2/76.3 |
| seq 2k, batch 1 | 2,118.8 | 2,436.3 | 58.0/52.6 |
| seq 2k, batch 8 | 2,869.9 | 4,721.8 | 119.2/76.3 |
| seq 4k, batch 1 | 2,682.8 | 4,053.1 | 66.7/56.0 |
| seq 4k, batch 5 | 2,902.4 | 4,785.4 | 136.6/83.0 |
| seq 8k, batch 1 | 2,743.9 | 4,459.3 | 84.2/62.8 |
| seq 8k, batch 2 | 2,818.2 | 4,585.3 | 119.2/76.3 |
| seq 16k, batch 1, also its largest batch | 2,614.8 | 4,060.6 | 119.2/76.3 |
| seq 32k, batch 1 | does not fit | not in the gain | -/103.3 |

Each change's lines under `halo/` against the gain it brought at seq 8k, batch 1, on top of the changes above it:

| Change | Lines added | Gain |
|---|---|---|
| Fused loss | 31 | 1.006, inside the noise; peak 84.2 to 72.4 GiB |
| Unweighted RMS norm | 37 | 1.089 |
| Message read | 15 | 1.007, inside the noise |
| Softcapped SwiGLU | 49 | 1.122 |
| Block attention residual | 323 | 1.124 |
| Message gate | 269 | 1.053, one launch |
| Short convolution | 233 | 1.035, one launch |
| Off switch | 11 | no change |
| L2 clips and output gate | 359 | 1.066 |
| Per-call checkpointing plan, opt-in | 266 | 1.034, outside the result |

The final diff adds 1562 lines and removes 121 in 17 files of `halo/`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 8192x1
```

It needs 1 GPU, was measured on an H200 and takes 4.2 minutes from an empty cache.

## What it builds on

- [Liger-Kernel](https://github.com/linkedin/Liger-Kernel): its fused linear cross-entropy scores the softcapped head.
- [PyTorch](https://github.com/pytorch/pytorch): `torch.nn.functional.rms_norm` runs the unweighted RMS norm.
- [Triton](https://github.com/triton-lang/triton): the five new kernel pairs are written in it.
- [Halo](https://github.com/whitecircle/halo) at the base commit: its fused GLU kernel pair, its `gradient_checkpointing_plan` and the conventions of its hyper-connection kernels.

## Limits

At batch 1 the step gains 15.6% at 1,024 tokens and 15.0% at 2,048, where the host binds it. The step-1 loss at 1,024 tokens, batch 1 has 0.2% of room inside its band. Nothing was measured on more than one GPU, on Inkling 2 Small or on another GPU type, and on one B200 only the kernel tests ran.

## Corrections to the brief

- The fused loss goes through Liger's kernel, which Halo already carried, so it needs no new log-prob path.
- The softcapped SwiGLU runs in Halo's expert layer, so that change lives in `halo/kernels/fused_glu.py`.
- The brief did not list the block attention residual, which was the largest chain of small operators.
- The brief expected short rows to gain most. They gain least, because the host binds the step there.

## Acknowledgment

- Rules read and accepted by: @buabaj, 2026-12-01
