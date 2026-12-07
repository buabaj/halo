# Inkling-2-Mini now trains 1.59 times faster on one H200

Team lead: @buabaj. I entered the Halo Competition on the track `opt-inkling`, in the SFT step time category.

I have a deep interest in Thinking Machines and the Inkling models, and above all in the loop inside them. Inkling-2-Mini has 24 layers and runs layers 6 to 17 three times on every forward pass, which makes 48 layer calls for one forward. I wanted to know what that loop costs when you train the model, and whether Halo could train it faster.

## I started somewhere else

I spent the first day of the competition on a different project. I called it Forgive Me, Father, and the idea was to train Mini to confess when it took a shortcut on a coding task. Before training anything I set a gate, which was to run 50 tasks with planted shortcuts on the base model and continue only if it cheated often enough to leave something to fix. Mini took no shortcut in any of the 50, and all 50 of its confessions were accurate. Good news about the model was the end of the project, so I closed it the same night.

What I kept was a profile of Mini's training step that I had taken on the way. One step launched about 40,000 GPU kernels and none of them stood out. The time went to long chains of small operations that cast to fp32 and back, and the looped layers ran theirs three times. On day two I moved to the optimization track with one aim, to make the step faster without changing what gets trained.

## What I changed

Each change computes the same function as the code it replaces. Halo's benchmark kit checks that on every run, by comparing the batches with the base's and holding the losses inside its bands.

- Four changes reuse code that Halo already carried. Liger's fused loss now scores Mini's softcapped head, torch's fused RMS norm runs the norm that has no weight, Halo's fused GLU kernels run the softcapped SwiGLU, and the loop reads the previous pass's messages once.
- Five are new Triton kernels, each with its own backward. They cover the attention block's residual, the loop's message gate, the short convolution, the L2 clips and the attention's output gate.
- On Hopper GPUs the attention kernel uses wider tiles.

The tiles cost the least code for what they gave, 20 lines for 11.9% at 8k, batch 1. The attention kernel's tiles had been sized for Blackwell, and a sweep on the H200 found a choice that cut the attention calls of an 8k step from 887 ms to 680 ms in a microbenchmark. Its backward tiles ran 28% slower on a B200, so the change applies to Hopper only.

The whole diff adds 1,582 lines to Halo in 18 files, and setting `HALO_INKLING2_KERNELS=0` turns the new kernels off.

## Freezing, then unfreezing

On 4 December I froze the code with seven changes in. The full run came back clean at 1.42, and that could have been the submission. Then a fresh profile of the frozen tree showed two chains that each still took about 5% of an 8k step, so I tagged the frozen tree as a fallback and unfroze.

| Step | Gain over the whole row |
|---|---|
| Frozen tree, seven changes | 1.421 |
| Kernels for the L2 clips and the output gate | 1.487 |
| Wider attention tiles on Hopper | 1.587 |
| The same code on Halo's newer base | 1.589 |

The last row matters to me because Halo tightened the kit's checks during the competition, and the result held on the stricter version.

## Results

The geometric mean over the row goes from 2,416.0 to 3,838.6 tokens per second, a gain of 1.5888. I measured it on one H200 with seed 42, 25 steps and 5 interleaved repeats a side, and every check passed on every repeat.

| Row | Base | Mine | Speedup | Peak GiB, base/mine |
|---|---|---|---|---|
| 1k, batch 1 | 1,077.7 | 1,228.3 | 1.140 | 53.6/51.0 |
| 1k, batch 16 | 2,706.8 | 4,462.1 | 1.648 | 119.2/76.3 |
| 2k, batch 1 | 2,106.0 | 2,413.1 | 1.146 | 58.0/52.6 |
| 2k, batch 8 | 2,875.7 | 5,072.5 | 1.764 | 119.2/76.3 |
| 4k, batch 1 | 2,682.3 | 4,253.9 | 1.586 | 66.7/56.0 |
| 4k, batch 5 | 2,906.8 | 5,230.0 | 1.799 | 136.6/83.0 |
| 8k, batch 1 | 2,749.5 | 5,009.2 | 1.822 | 84.2/62.8 |
| 8k, batch 2 | 2,826.6 | 5,169.0 | 1.829 | 119.2/76.3 |
| 16k, batch 1 | 2,619.7 | 4,681.9 | 1.787 | 119.2/76.3 |

A 32k row runs out of memory on the base. With the changes it trains at 3,851.4 tokens a second in 103.3 GiB, and the kit leaves that row out of the gain because the base has nothing to compare it with.

The gain is uneven. Batch 1 at 1k and 2k gains 14.0% and 14.6%, because the CPU side of the step is the limit there and a faster GPU kernel cannot help it. Every other shape gains between 59% and 83%.

I also ran four of the row's points on one B200 against its own base, at 3 repeats a side. Every check passes there too, and the gain over the four is 1.463, against 1.578 for the same four on the H200. Blackwell keeps the attention tiles Halo shipped, so the Hopper tile change adds nothing on that card.

| Row on the B200 | Base | Mine | Speedup |
|---|---|---|---|
| 1k, batch 1 | 1,398.7 | 1,571.4 | 1.123 |
| 4k, batch 1 | 3,785.7 | 5,530.0 | 1.461 |
| 8k, batch 1 | 3,835.7 | 6,373.4 | 1.662 |
| 8k, batch 2 | 3,884.2 | 6,526.7 | 1.680 |

## Reproduce it

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 8192x1
```

It needs one GPU and took 4.1 minutes on an H200 from an empty cache. The code is on the branch `tight-loop-unfrozen` of my fork, [buabaj/halo](https://github.com/buabaj/halo), and the full run's records are under `competition/tight-loop/`.

## What this does not cover

- The result is from one H200, and nothing ran on more than one GPU or on Inkling 2 Small.
- On the B200 I measured four points and not the whole row.
- The step-1 loss at 1k, batch 1 has 0.38% of room inside its band on the H200 and 0.25% on the B200.
- The diff also carries an opt-in checkpointing plan that is off by default and adds nothing to the result.

## The credits ran out

Every run was on Modal. The competition's Modal credits covered $230, and on 7 December I found out they were gone and that about $73 had already gone to my own card. I stopped the run I had going, which was the B200 comparison, and then decided it was worth paying for and started it again. By the end of that day Modal had metered $310.64 for December, and $80.10 of it was mine.

## What I built on

- [Liger-Kernel](https://github.com/linkedin/Liger-Kernel): its fused linear cross-entropy scores the softcapped head.
- [PyTorch](https://github.com/pytorch/pytorch): `torch.nn.functional.rms_norm` runs the unweighted norm, and FlexAttention's `kernel_options` carry the attention tiles.
- [Triton](https://github.com/triton-lang/triton): the five new kernels are written in it.
- [Halo](https://github.com/whitecircle/halo): its fused GLU kernels, its `gradient_checkpointing_plan` and the conventions of its hyper-connection kernels.

## Platforms used

- **Modal**: every measurement ran there. The benchmark runs and profiles used an H200, with one benchmark subset on a B200. The kernel tests used an L4, an H200 and a B200, and Halo's CPU tests ran on CPU containers. December's usage came to $310.64 through the 7th.
- **HuggingFace**: the model and the dataset come from the Hub.
- **Lovable**: this page is hosted there.
- **GitHub**: the code and its history.

I worked with Claude Code as my coding agent.
