"""Modal jobs that measure Inkling-2-Mini's LoRA SFT step on unmodified Halo: the reference row's baseline, torch
profiler traces with memory snapshots, a py-spy capture and a fit test per sweep length. The checkout is mounted
read-only beside the image's Halo, and every config a job changes is a scratch copy outside the kit. Launch from the
repository root: ``modal run -m mini_profile.modal_app::<entrypoint>``."""

import json
import os
import shutil
import statistics
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import modal

from mini_profile.flamegraph import summarize_flamegraph
from mini_profile.memory_analysis import summarize_snapshot
from mini_profile.trace_analysis import summarize_trace

ROW = "inkling2-mini-sft-lora-1gpu"
IMAGE_TAG = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
SWEEP_LENGTHS = (1024, 2048, 4096, 8192, 16384, 32768)
SCRATCH = Path("/mnt/halo")
CHECKOUT = Path("/checkout")
IMAGE_HALO = Path("/workspace")
REFERENCE_ROOT = SCRATCH / "reference"
RESULTS = SCRATCH / "mini-profile"
# The container's own disk: a launch writes many small files, which the Volume is slow at.
LOCAL_RUNS = Path("/tmp/mini-profile")

_PROFILED_STEPS = 12
_FIT_STEPS = 2
_PY_SPY_AFTER_STEP = 8
_PY_SPY_SECONDS = 8
_LAUNCH_TIMEOUT_S = 600
_STEP_MARK = "'loss':"
_TRAINER_COMMAND = "recording.py scripts/training/sft.py"
_GPU_SAMPLE_MS = 100
_LOG_TAIL_CHARS = 5000
_WORKBOOK_ROWS = 30
_LAYER_CLASS = "DecoderLayer"
# Tried in order against "phase=...; module=...; op=...; node=..." of a kernel's launch, a module or an autograd node.
_COMPONENTS = [
    ("expert GEMMs", r"op=aten::_grouped_mm|node=_GroupedMMFunctionBackward"),
    ("attention kernel", r"flex_attention|node=CompiledFunctionBackward"),
    ("LoRA adapters", r"module=[^;]*Linear > Linear;[^;]*(\[16, |, 16\])"),
    ("head and loss", r"ForConditionalGeneration > (Linear|\w*Softcap|\w*CrossEntropy\w*)"),
    ("message read and gates", r"module=[^;]*(MessageAttentionResidual|MessageGate)"),
    ("expert routing, activation and combine", r"module=[^;]*MoELayer"),
    ("attention projections, clips, convolutions and bias", r"module=[^;]*(SlidingAttention|FullAttention)"),
    ("block residual", r"module=[^;]*BlockAttentionResidual"),
    ("layer convolutions", r"module=[^;]*ShortConvolution"),
    ("layer norms", r"module=[^;]*RMSNorm"),
    ("optimizer", r"phase=optimizer"),
    ("backward of the layers' small operators", r"phase=backward inside a layer"),
    ("backward outside the layers", r"phase=backward outside"),
    ("layer glue", r"module=[^;]*DecoderLayer"),
]
# Run in the image's interpreter: openpyxl comes with TraceLens and is not needed to import this module.
_WORKBOOK_READER = """
import json, sys, openpyxl
book = openpyxl.load_workbook(sys.argv[1], read_only=True, data_only=True)
rows = int(sys.argv[2])
print(json.dumps({sheet.title: [[None if cell is None else str(cell)[:80] for cell in row]
      for row in sheet.iter_rows(max_row=rows, values_only=True)] for sheet in book.worksheets}))
"""
# Optional launches start only inside this budget, which keeps the job under its spend cap on one H200.
_OPTIONAL_LAUNCH_BUDGET_S = 25 * 60
_PROFILER_CONFIG = """
# --- Profiling: added to a scratch copy of the row's config, outside the kit ---
enable_torch_profiler: true
profiler_output_dir: {output_dir}
profiler_wait: 5
profiler_warmup: 1
profiler_active: 3
profiler_ranks: "0"
profiler_record_memory_snapshot: {memory_snapshot}
report_mfu_diagnostics: true
"""

image = (
    modal.Image.from_registry(IMAGE_TAG)
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": str(CHECKOUT),
            # A launch's log is read while it runs, to stamp its steps.
            "PYTHONUNBUFFERED": "1",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "HF_HOME": str(SCRATCH / "hf"),
            "HALO_DATA_ROOT": str(SCRATCH),
        }
    )
    .add_local_dir(
        Path(__file__).resolve().parents[1],
        str(CHECKOUT),
        ignore=[".git", "**/__pycache__", "confessions/results", "**/*.log"],
    )
)
volume = modal.Volume.from_name("confessions", create_if_missing=True, version=2)
app = modal.App("mini-profile", image=image, volumes={str(SCRATCH): volume})

with image.imports():
    import yaml

    from scripts.benchmarks.reference.launching import (
        launch_command,
        launch_env,
        launch_overrides,
        render_config,
        run_launch,
    )
    from scripts.benchmarks.reference.rows import Point, load_rows


def _halo_files_differing_from_image() -> list[str]:
    """Paths under ``halo/`` whose bytes differ between the mounted checkout and the image, or that one side lacks."""
    paths = {
        path.relative_to(root).as_posix() for root in (CHECKOUT, IMAGE_HALO) for path in (root / "halo").rglob("*.py")
    }
    return sorted(
        path
        for path in paths
        if not ((CHECKOUT / path).is_file() and (IMAGE_HALO / path).is_file())
        or (CHECKOUT / path).read_bytes() != (IMAGE_HALO / path).read_bytes()
    )


@app.function(cpu=16, memory=32768, timeout=40 * 60)
def prepare(lengths: list[int]) -> dict:
    """Build the row's data at ``lengths`` on CPU, check that the checkout's Halo is the image's, and return the
    transformers source of the model for reading."""
    os.chdir(CHECKOUT)
    command = [sys.executable, "scripts/benchmarks/reference/compare.py", "data", ROW, "--root", str(REFERENCE_ROOT)]
    for length in lengths:
        command += ["--seq", str(length)]
    built = subprocess.run(command, capture_output=True, text=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    volume.commit()
    modeling = subprocess.run(
        [
            sys.executable,
            "-c",
            "import transformers.models.inkling2_loop.modeling_inkling2_loop as m; print(m.__file__)",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    return {
        "halo_files_differing_from_image": _halo_files_differing_from_image(),
        "data_returncode": built.returncode,
        "data_output": (built.stdout + built.stderr)[-4000:],
        "modeling_path": modeling,
        "modeling_source": Path(modeling).read_text(),
    }


@app.local_entrypoint()
def prepare_data(source_out: str) -> None:
    """Run :func:`prepare` for every sweep length and write the model's transformers source to ``source_out``."""
    result = prepare.remote(list(SWEEP_LENGTHS))
    Path(source_out).write_text(result.pop("modeling_source"))
    sys.stdout.write(json.dumps(result, indent=2) + "\n")


def _query(command: list[str]) -> str:
    return subprocess.run(command, capture_output=True, text=True).stdout.strip()


class _Watch(threading.Thread):
    """Beside one launch: samples the GPU, stamps the time each training step is first seen in the launch's log
    and, when asked, records a py-spy flame graph once the launch has trained ``_PY_SPY_AFTER_STEP`` steps."""

    def __init__(self, log: Path, saved: Path, py_spy: bool):
        super().__init__(daemon=True)
        self.log = log
        self.saved = saved
        self.py_spy = py_spy
        self.step_times: dict[int, float] = {}
        self.py_spy_result: dict | None = None
        self._done = threading.Event()
        saved.mkdir(parents=True, exist_ok=True)
        self._samples = (saved / "gpu.csv").open("w")
        self._sampler = subprocess.Popen(
            [
                "nvidia-smi",
                "--query-gpu=timestamp,utilization.gpu,power.draw,memory.used",
                "--format=csv,noheader,nounits",
                "-lms",
                str(_GPU_SAMPLE_MS),
            ],
            stdout=self._samples,
        )

    def run(self) -> None:
        seen = 0
        while not self._done.wait(0.05):
            steps = self.log.read_text(errors="replace").count(_STEP_MARK) if self.log.exists() else 0
            for step in range(seen + 1, steps + 1):
                self.step_times[step] = time.time()
            seen = max(seen, steps)
            if self.py_spy and self.py_spy_result is None and seen >= _PY_SPY_AFTER_STEP:
                self.py_spy_result = self._record_py_spy()

    def close(self) -> None:
        self._done.set()
        self.join()
        self._sampler.terminate()
        self._sampler.wait()
        self._samples.close()

    def gpu_utilization(self, first_step: int) -> dict | None:
        """nvidia-smi's utilization over the steps after ``first_step``: the share of each sample period in which
        a kernel ran, as a mean and as the share of samples below 50%."""
        if first_step not in self.step_times:
            return None
        start, end = self.step_times[first_step], self.step_times[max(self.step_times)]
        values = []
        for line in (self.saved / "gpu.csv").read_text().splitlines():
            stamp, utilization, *_ = (field.strip() for field in line.split(","))
            if start <= datetime.strptime(stamp, "%Y/%m/%d %H:%M:%S.%f").timestamp() <= end:
                values.append(float(utilization))
        if not values:
            return None
        return {
            "samples": len(values),
            "mean_percent": round(statistics.fmean(values), 1),
            "share_of_samples_below_50_percent": round(sum(value < 50 for value in values) / len(values), 3),
        }

    def _record_py_spy(self) -> dict:
        """Halo's py-spy tool on the training process, named by pid: left to itself the tool looks for torchrun's
        children, and this row runs under plain python."""
        output = self.saved / "py-spy"
        trainer = _query(["pgrep", "-n", "-f", _TRAINER_COMMAND])
        if not trainer:
            return {"returncode": None, "output": f"no process matches {_TRAINER_COMMAND!r}", "flamegraphs": {}}
        completed = subprocess.run(
            [
                sys.executable,
                "scripts/profiling/py_spy_diag.py",
                "record",
                "--pid",
                trainer,
                "--duration",
                str(_PY_SPY_SECONDS),
                "--output_dir",
                str(output),
            ],
            cwd=CHECKOUT,
            capture_output=True,
            text=True,
        )
        graphs = sorted(output.rglob("*.svg"))
        return {
            "returncode": completed.returncode,
            "output": (completed.stdout + completed.stderr)[-2000:],
            "flamegraphs": {graph.name: summarize_flamegraph(graph.read_text()) for graph in graphs},
        }


def _finish_launch(name: str, seq: int, run_dir: Path, outcome: str, seconds: float, watch: _Watch) -> dict:
    """What one launch left behind, with its small files copied to the Volume."""
    saved = RESULTS / name
    recording = run_dir / "recording.json"
    for small in ("config.yaml", "recording.json", "measure.json", "launch.log"):
        if (run_dir / small).exists():
            shutil.copy(run_dir / small, saved / small)
    log = (run_dir / "launch.log").read_text(errors="replace") if (run_dir / "launch.log").exists() else ""
    entry = {
        "name": name,
        "seq": seq,
        "outcome": outcome,
        "seconds": round(seconds, 1),
        "recording": json.loads(recording.read_text()) if recording.exists() else None,
        "gpu_utilization_after_step_5": watch.gpu_utilization(5),
        "py_spy": watch.py_spy_result,
        "log_tail": log[-_LOG_TAIL_CHARS:],
    }
    if entry["recording"] is not None:
        for bulky in ("batch_digests", "layout_digests"):
            entry["recording"].pop(bulky, None)
    return entry


def _measure(name: str, seq: int, py_spy: bool = False) -> dict:
    """One ``compare.py measure`` launch of the row at batch 1: the kit's own measurement of the tree."""
    run_dir = LOCAL_RUNS / name
    watch = _Watch(run_dir / "launch.log", RESULTS / name, py_spy)
    watch.start()
    started = time.monotonic()
    completed = subprocess.run(
        [
            sys.executable,
            "scripts/benchmarks/reference/compare.py",
            "measure",
            ROW,
            "--point",
            f"{seq}x1",
            "--root",
            str(REFERENCE_ROOT),
            "--out",
            str(run_dir),
        ],
        cwd=CHECKOUT,
        capture_output=True,
        text=True,
    )
    watch.close()
    outcome = "fits" if completed.returncode == 0 else (completed.stdout + completed.stderr)[-1500:]
    return _finish_launch(name, seq, run_dir, outcome, time.monotonic() - started, watch)


def _launch(row: dict, name: str, seq: int, steps: int, extra_config: str = "", root: Path = REFERENCE_ROOT) -> dict:
    """One launch of the row's training script through the kit's recorder, at batch 1 and ``steps`` steps, from a
    scratch copy of the row's config with ``extra_config`` appended, on the data under ``root``."""
    run_dir = LOCAL_RUNS / name
    run_dir.mkdir(parents=True, exist_ok=True)
    env = launch_env(root, row, Point(seq, 1), steps, run_dir)
    template = (CHECKOUT / row["config"]).read_text()
    config = run_dir / "config.yaml"
    config.write_text(render_config(template, env) + extra_config)
    variables = {**row.get("env", {}), **env, "HF_DATASETS_CACHE": str(run_dir / "datasets-cache")}
    command = launch_command(row, config, launch_overrides(row, yaml.safe_load(template)))
    watch = _Watch(run_dir / "launch.log", RESULTS / name, py_spy=False)
    watch.start()
    started = time.monotonic()
    outcome = run_launch(command, CHECKOUT, variables, run_dir / "launch.log", _LAUNCH_TIMEOUT_S)
    watch.close()
    return _finish_launch(name, seq, run_dir, outcome, time.monotonic() - started, watch)


@app.function(gpu="H200", cpu=8, timeout=34 * 60)
def profile(head_commit: str) -> dict:
    """Every GPU launch of the profile on one H200, in order: the row's baseline at 1,024 tokens cold (with the
    py-spy capture) and warm, at 2,048 tokens, a profiled launch at each, then a two-step fit test per longer
    length while the time budget lasts. Each launch's result is saved to the Volume as it ends."""
    started = time.monotonic()
    os.chdir(CHECKOUT)
    row = load_rows()[ROW]
    report = {
        "gpu": _query(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"]),
        "cpu": _query(["sh", "-c", "grep -m1 'model name' /proc/cpuinfo | cut -d: -f2"]),
        "cpus_available": len(os.sched_getaffinity(0)),
        "image": IMAGE_TAG,
        "head_commit": head_commit,
        "halo_files_differing_from_image": _halo_files_differing_from_image(),
        "launches": [],
        "skipped_for_time": [],
    }

    def keep(entry: dict) -> None:
        report["launches"].append(entry)
        report["seconds"] = round(time.monotonic() - started, 1)
        (RESULTS / "launches.json").write_text(json.dumps(report, indent=1))
        volume.commit()

    RESULTS.mkdir(parents=True, exist_ok=True)
    keep(_measure("baseline-1024-cold", 1024, py_spy=True))
    keep(_measure("baseline-1024", 1024))
    keep(_measure("baseline-2048", 2048))
    for seq in (1024, 2048):
        name = f"profiled-{seq}"
        extra = _PROFILER_CONFIG.format(output_dir=RESULTS / name / "torch", memory_snapshot="true")
        keep(_launch(row, name, seq, _PROFILED_STEPS, extra))
    for seq in (16384, 32768, 8192, 4096):
        if time.monotonic() - started > _OPTIONAL_LAUNCH_BUDGET_S:
            report["skipped_for_time"].append(seq)
            continue
        keep(_launch(row, f"fit-{seq}", seq, _FIT_STEPS))
    return report


@app.function(gpu="H200", cpu=8, timeout=25 * 60)
def profile_lengths(label: str, lengths: list[int], data_archive: str) -> dict:
    """A profiled launch of the checkout's Halo at each of ``lengths``, without the memory snapshot, on the kit data
    in the Volume's ``data_archive``. Results go under ``label`` in the results folder."""
    os.chdir(CHECKOUT)
    row = load_rows()[ROW]
    root = LOCAL_RUNS / "reference"
    root.mkdir(parents=True, exist_ok=True)
    subprocess.run(["tar", "-xf", str(SCRATCH / data_archive), "-C", str(root)], check=True)
    report = {
        "gpu": _query(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"]),
        "cpus_available": len(os.sched_getaffinity(0)),
        "image": IMAGE_TAG,
        "halo_files_differing_from_image": _halo_files_differing_from_image(),
        "launches": [],
    }
    for seq in lengths:
        name = f"{label}/profiled-{seq}"
        extra = _PROFILER_CONFIG.format(output_dir=RESULTS / name / "torch", memory_snapshot="false")
        report["launches"].append(_launch(row, name, seq, _PROFILED_STEPS, extra, root))
        (RESULTS / label / "launches.json").write_text(json.dumps(report, indent=1))
        volume.commit()
    return report


@app.function(cpu=8, memory=65536, timeout=40 * 60)
def analyze(label: str = "") -> dict:
    """Read every profiled launch's trace and memory snapshot under ``label`` on CPU, and run Halo's trace report
    over the traces."""
    os.chdir(CHECKOUT)
    results = {}
    for run in sorted((RESULTS / label).glob("profiled-*")):
        traces = run / "torch"
        entry: dict = {"files": {path.name: path.stat().st_size for path in sorted(traces.glob("*"))}}
        for trace in sorted(traces.glob("*.trace.json.gz")):
            entry["trace"] = summarize_trace(trace, _LAYER_CLASS, _COMPONENTS)
        for snapshot in sorted(traces.glob("mem-*.pickle")):
            entry["memory"] = summarize_snapshot(snapshot)
        entry["top_ops"] = [path.read_text()[:6000] for path in sorted(traces.glob("*.top_ops.txt"))]
        reported = subprocess.run(
            [sys.executable, "scripts/profiling/trace_report.py", str(traces)], capture_output=True, text=True
        )
        entry["trace_report"] = {
            "returncode": reported.returncode,
            "output": (reported.stdout + reported.stderr)[-3000:],
            "workbooks": {
                book.name: json.loads(
                    subprocess.run(
                        [sys.executable, "-c", _WORKBOOK_READER, str(book), str(_WORKBOOK_ROWS)],
                        capture_output=True,
                        text=True,
                        check=True,
                    ).stdout
                )
                for book in sorted(traces.glob("*.xlsx"))
            },
        }
        (run / "analysis.json").write_text(json.dumps(entry, indent=1))
        volume.commit()
        results[run.name] = entry
    return results


@app.local_entrypoint()
def profile_step(output: str) -> None:
    """Run :func:`profile` and write its report to ``output``."""
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    Path(output).write_text(json.dumps(profile.remote(head), indent=1))


@app.local_entrypoint()
def profile_head(label: str, lengths: str, data_archive: str, output: str) -> None:
    """Run :func:`profile_lengths` at the comma-separated ``lengths`` and write its report to ``output``."""
    report = profile_lengths.remote(label, [int(length) for length in lengths.split(",")], data_archive)
    Path(output).write_text(json.dumps(report, indent=1))


@app.local_entrypoint()
def analyze_traces(output: str, label: str = "") -> None:
    """Run :func:`analyze` on the launches under ``label`` and write its tables to ``output``."""
    Path(output).write_text(json.dumps(analyze.remote(label), indent=1))
