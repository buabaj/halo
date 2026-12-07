"""Modal jobs that run one shell command in the Halo image from the mounted checkout, git history included: the CPU
tests and linters without a GPU, kernel tests on one L4, GPU tests, microbenchmarks or reference-kit commands on one
H200, and the same on one B200 in the Blackwell image. Launch from ``competition/``: ``modal run -m
mini_profile.dev_app::cpu --command "<command>"`` (or ``::l4``, ``::h200``, ``::b200``, or ``::cpu_shards`` for one
command over several containers)."""

import os
import subprocess
import sys
import time
from pathlib import Path

import modal

IMAGE_TAG = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
BLACKWELL_IMAGE_TAG = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
SCRATCH = Path("/mnt/halo")
CHECKOUT = Path("/checkout")

_OUTPUT_TAIL_CHARS = 60_000
# Read where ``modal run`` is typed: a full reference-kit run asks for more cores and hours than a check does.
_H200_CORES = float(os.environ.get("MINI_DEV_H200_CORES", "8"))
_H200_MINUTES = int(os.environ.get("MINI_DEV_H200_MINUTES", "100"))
_B200_CORES = float(os.environ.get("MINI_DEV_B200_CORES", "8"))


def _image(tag: str) -> modal.Image:
    """The Halo image ``tag`` with the checkout mounted over it."""
    return (
        modal.Image.from_registry(tag)
        .entrypoint([])
        .env(
            {
                "PYTHONPATH": str(CHECKOUT),
                "PYTHONUNBUFFERED": "1",
                "PYTHONDONTWRITEBYTECODE": "1",
                "CUDA_DEVICE_MAX_CONNECTIONS": "1",
                "HF_HOME": str(SCRATCH / "hf"),
                "HALO_DATA_ROOT": str(SCRATCH),
                "GIT_CONFIG_COUNT": "1",
                "GIT_CONFIG_KEY_0": "safe.directory",
                "GIT_CONFIG_VALUE_0": "*",
            }
        )
        .add_local_dir(
            Path(__file__).resolve().parents[2],
            str(CHECKOUT),
            ignore=["**/__pycache__", "**/*.log", ".ruff_cache", ".pytest_cache"],
        )
    )


image = _image(IMAGE_TAG)
volume = modal.Volume.from_name("confessions", create_if_missing=True, version=2)
app = modal.App("mini-dev", image=image, volumes={str(SCRATCH): volume})


def _run(command: str) -> dict:
    started = time.monotonic()
    done = subprocess.run(
        ["bash", "-lc", command],
        cwd=CHECKOUT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    volume.commit()
    return {
        "exit_code": done.returncode,
        "seconds": round(time.monotonic() - started, 1),
        "output": done.stdout[-_OUTPUT_TAIL_CHARS:],
    }


@app.function(cpu=8, memory=32768, timeout=180 * 60)
def run_on_cpu(command: str) -> dict:
    return _run(command)


@app.function(gpu="H200", cpu=_H200_CORES, memory=65536, timeout=_H200_MINUTES * 60)
def run_on_h200(command: str) -> dict:
    return _run(command)


@app.function(gpu="L4", cpu=8, memory=32768, timeout=40 * 60)
def run_on_l4(command: str) -> dict:
    return _run(command)


@app.function(image=_image(BLACKWELL_IMAGE_TAG), gpu="B200", cpu=_B200_CORES, memory=65536, timeout=100 * 60)
def run_on_b200(command: str) -> dict:
    return _run(command)


def _report(result: dict) -> None:
    sys.stdout.write(result["output"])
    sys.stdout.write(f"\n[exit {result['exit_code']} after {result['seconds']} s]\n")


@app.local_entrypoint()
def cpu(command: str) -> None:
    _report(run_on_cpu.remote(command))


@app.local_entrypoint()
def cpu_shards(command: str, shards: int, only: str = "") -> None:
    """Run ``command`` in ``shards`` containers at once, each with ``{shard}`` replaced by its index, or in one
    container for each of the comma-separated indices in ``only``."""
    indices = [int(index) for index in only.split(",")] if only else list(range(shards))
    commands = [command.replace("{shard}", str(index)) for index in indices]
    for index, result in zip(indices, run_on_cpu.map(commands), strict=True):
        sys.stdout.write(f"--- shard {index} ---\n")
        _report(result)


@app.local_entrypoint()
def h200(command: str) -> None:
    _report(run_on_h200.remote(command))


@app.local_entrypoint()
def l4(command: str) -> None:
    _report(run_on_l4.remote(command))


@app.local_entrypoint()
def b200(command: str) -> None:
    _report(run_on_b200.remote(command))
