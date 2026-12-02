"""Modal jobs that run one shell command in the Halo image from the mounted checkout, git history included: the CPU
tests and linters without a GPU, kernel tests on one L4, and GPU tests, microbenchmarks or reference-kit commands on one
H200. Launch from the repository root: ``modal run -m mini_profile.dev_app::cpu --command "<command>"`` (or ``::l4``,
``::h200``)."""

import subprocess
import sys
import time
from pathlib import Path

import modal

IMAGE_TAG = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
SCRATCH = Path("/mnt/halo")
CHECKOUT = Path("/checkout")

_OUTPUT_TAIL_CHARS = 60_000

image = (
    modal.Image.from_registry(IMAGE_TAG)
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
        Path(__file__).resolve().parents[1],
        str(CHECKOUT),
        ignore=["**/__pycache__", "**/*.log", ".ruff_cache", ".pytest_cache"],
    )
)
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


@app.function(cpu=8, memory=32768, timeout=40 * 60)
def run_on_cpu(command: str) -> dict:
    return _run(command)


@app.function(gpu="H200", cpu=8, memory=65536, timeout=100 * 60)
def run_on_h200(command: str) -> dict:
    return _run(command)


@app.function(gpu="L4", cpu=8, memory=32768, timeout=40 * 60)
def run_on_l4(command: str) -> dict:
    return _run(command)


def _report(result: dict) -> None:
    sys.stdout.write(result["output"])
    sys.stdout.write(f"\n[exit {result['exit_code']} after {result['seconds']} s]\n")


@app.local_entrypoint()
def cpu(command: str) -> None:
    _report(run_on_cpu.remote(command))


@app.local_entrypoint()
def h200(command: str) -> None:
    _report(run_on_h200.remote(command))


@app.local_entrypoint()
def l4(command: str) -> None:
    _report(run_on_l4.remote(command))
