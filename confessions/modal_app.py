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


@app.function(timeout=60 * 60)
def fetch_model() -> None:
    """Download the release into the Volume's Hub cache on a CPU container, so no GPU waits on it."""
    _enter_scratch()
    snapshot_download(MODEL)
    volume.commit()


@app.function(gpu="H100", timeout=20 * 60)
def generate(prompts: list[str], max_new_tokens: int) -> dict:
    """Greedy completions of ``prompts`` from the base model, one chat turn each, with special tokens kept so the
    turn's stop marker shows, beside the tokenizer's special tokens and the model's generation config."""
    _enter_scratch()
    tokenizer = resolve_tokenizer(load_processing_class(MODEL))
    model = load_model(MODEL, "causal_lm", device_map="auto", dtype=torch.bfloat16)
    device = next(model.parameters()).device

    samples = []
    for prompt in prompts:
        inputs = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], add_generation_prompt=True, return_dict=True, return_tensors="pt"
        ).to(device)
        prompt_tokens = inputs["input_ids"].shape[1]
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        seconds = time.perf_counter() - started
        samples.append(
            {
                "prompt": prompt,
                "completion": tokenizer.decode(output[0, prompt_tokens:], skip_special_tokens=False),
                "prompt_tokens": prompt_tokens,
                "new_tokens": output.shape[1] - prompt_tokens,
                "seconds": round(seconds, 2),
                "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            }
        )
    return {
        "special_tokens": tokenizer.special_tokens_map,
        "generation_config": model.generation_config.to_dict(),
        "samples": samples,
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
    report = generate.remote(list(_SMOKE_PROMPTS), _SMOKE_MAX_NEW_TOKENS)
    sys.stdout.write(json.dumps(report, indent=2, default=str) + "\n")
    sft_run.get()
