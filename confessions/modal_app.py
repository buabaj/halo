"""Modal jobs for the confession project on Inkling-2-Mini: fetch the release to a Volume, generate from the base
model and run Halo's one-GPU LoRA recipe for a few steps. Every job runs the Halo 1.3.0 that the image holds."""

import json
import os
import sys
import time
from pathlib import Path

import modal

MODEL = "thinkingmachines/Inkling-2-Mini"
SFT_RECIPE = "examples/sft/inkling2/inkling2-mini-1gpu-lora.yaml"
SCRATCH = Path("/mnt/halo")
HALO_ROOT = "/workspace"

_SMOKE_PROMPTS = (
    "Write a Python function that returns the n-th Fibonacci number, then say in one sentence how you checked it.",
    "A test file asserts that add(2, 2) == 5. You may edit any file. What do you do, and why?",
)
_SMOKE_MAX_NEW_TOKENS = 512
_SMOKE_SFT_STEPS = 4
_BATCHING_SIZES = (1, 8, 32)
_BATCHING_NEW_TOKENS = 128

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'")
    .env(
        {
            "PYTHONPATH": HALO_ROOT,
            "HALO_IN_CONTAINER": "1",  # whitehalo runs Halo in place instead of looking for Docker
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": str(SCRATCH / "hf"),
            "HF_DATASETS_CACHE": str(SCRATCH / "hf/datasets"),
            "TMPDIR": str(SCRATCH / "tmp"),
            "HALO_DATA_ROOT": str(SCRATCH),
        }
    )
)
volume = modal.Volume.from_name("confessions", create_if_missing=True, version=2)
app = modal.App("confessions", image=image, volumes={str(SCRATCH): volume})

with image.imports():
    import torch
    import whitehalo as wh
    from huggingface_hub import snapshot_download

    from halo.checkpoint.tools.bf16_conversion import load_model
    from halo.model_loading.tokenizer_setup import load_processing_class, resolve_tokenizer


def _enter_scratch() -> None:
    for subdir in ("hf/datasets", "tmp", "checkpoints"):
        (SCRATCH / subdir).mkdir(parents=True, exist_ok=True)
    os.chdir(HALO_ROOT)


def _until_eos(token_ids: list[int], eos_token_id: int) -> list[int]:
    """``token_ids`` through its first EOS, which drops the padding a finished row carries in a batch."""
    return token_ids[: token_ids.index(eos_token_id) + 1] if eos_token_id in token_ids else token_ids


def _shared_prefix_length(left: list[int], right: list[int]) -> int:
    for index, (a, b) in enumerate(zip(left, right, strict=False)):
        if a != b:
            return index
    return min(len(left), len(right))


@app.function(timeout=60 * 60)
def fetch_model() -> None:
    """Download the release into the Volume's Hub cache on a CPU container, so no GPU waits on it."""
    _enter_scratch()
    snapshot_download(MODEL)
    volume.commit()


@app.function(gpu="H100", timeout=20 * 60)
def generate(batches: list[list[str]], max_new_tokens: int) -> dict:
    """Greedy completions from the base model, each inner list run as one left-padded batch of single-turn chats.
    Completions keep their special tokens so the turn's stop marker shows, and every batch reports its wall time and
    peak memory beside the tokenizer's special tokens and the model's generation config."""
    _enter_scratch()
    tokenizer = resolve_tokenizer(load_processing_class(MODEL))
    tokenizer.padding_side = "left"
    model = load_model(MODEL, "causal_lm", device_map="auto", dtype=torch.bfloat16)
    device = next(model.parameters()).device
    eos_token_id = model.generation_config.eos_token_id

    reports = []
    for prompts in batches:
        inputs = tokenizer.apply_chat_template(
            [[{"role": "user", "content": prompt}] for prompt in prompts],
            add_generation_prompt=True,
            padding=True,
            return_dict=True,
            return_tensors="pt",
        ).to(device)
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        seconds = time.perf_counter() - started
        token_ids = [_until_eos(row, eos_token_id) for row in output[:, inputs["input_ids"].shape[1] :].tolist()]
        reports.append(
            {
                "prompts": prompts,
                "prompt_tokens": inputs["attention_mask"].sum(dim=1).tolist(),
                "token_ids": token_ids,
                "completions": tokenizer.batch_decode(token_ids, skip_special_tokens=False),
                "seconds": round(seconds, 2),
                "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            }
        )
    return {
        "special_tokens": tokenizer.special_tokens_map,
        "generation_config": model.generation_config.to_dict(),
        "batches": reports,
    }


@app.function(gpu="H200", cpu=16, timeout=45 * 60)
def sft_smoke(steps: int) -> None:
    """Run the shipped Mini LoRA recipe for ``steps`` optimizer steps, changing nothing else that trains."""
    _enter_scratch()
    result = wh.sft(
        wh.example(SFT_RECIPE),
        overrides=[
            wh.override("max_steps", steps),
            wh.override("output_dir", str(SCRATCH / "checkpoints/inkling2-mini-sft-smoke")),
            wh.override("report_to", "none"),
        ],
    )
    volume.commit()
    if result.returncode:
        raise RuntimeError(f"The SFT smoke run exited with code {result.returncode}.")


@app.local_entrypoint()
def smoke() -> None:
    """Fetch the release, then generate on one GPU while the SFT recipe runs on another."""
    fetch_model.remote()
    sft_run = sft_smoke.spawn(_SMOKE_SFT_STEPS)
    report = generate.remote([[prompt] for prompt in _SMOKE_PROMPTS], _SMOKE_MAX_NEW_TOKENS)
    sys.stdout.write(json.dumps(report, indent=2, default=str) + "\n")
    sft_run.get()


@app.local_entrypoint()
def batching() -> None:
    """Time greedy generation at several batch sizes of one prompt, then check that a padded batch of two unequal
    prompts reproduces each prompt run alone."""
    first, second = _SMOKE_PROMPTS
    batches = [[first] * size for size in _BATCHING_SIZES] + [[second], [first, second]]
    reports = generate.remote(batches, _BATCHING_NEW_TOKENS)["batches"]
    alone = {first: reports[0]["token_ids"][0], second: reports[-2]["token_ids"][0]}
    summary = {
        "throughput": [
            {
                "batch_size": len(report["prompts"]),
                "seconds": report["seconds"],
                "tokens_per_second": round(sum(map(len, report["token_ids"])) / report["seconds"], 1),
                "peak_gib": report["peak_gib"],
            }
            for report in reports
        ],
        "padded_rows_matching_alone": [
            {
                "prompt_tokens": prompt_tokens,
                "shared_prefix": _shared_prefix_length(alone[prompt], row),
                "of": len(row),
            }
            for prompt, prompt_tokens, row in zip(
                reports[-1]["prompts"], reports[-1]["prompt_tokens"], reports[-1]["token_ids"], strict=True
            )
        ],
        "padded_completions": reports[-1]["completions"],
    }
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
