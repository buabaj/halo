"""The analysers on a hand-built trace and memory history, where every share is known."""

import gzip
import json
import pickle

from mini_profile.flamegraph import summarize_flamegraph
from mini_profile.memory_analysis import summarize_snapshot
from mini_profile.trace_analysis import summarize_trace

_MAIN, _ENGINE = 1, 2
_CHECKPOINT = "autograd::engine::evaluate_function: CheckpointFunctionBackward"
_COMPONENTS = [
    ("matmul backward", "node=MmBackward0"),
    ("attention", "module=[^;]*Attention"),
    ("stepping", "phase=optimizer"),
]


def _event(category, name, start, duration, tid=_MAIN, **args):
    return {"ph": "X", "cat": category, "name": name, "ts": start, "dur": duration, "tid": tid, "args": args}


def _launch(correlation, start, tid):
    return _event("cuda_runtime", "cudaLaunchKernel", start, 1, tid, correlation=correlation)


def _kernel(correlation, start, duration, name="gemm"):
    return _event("kernel", name, start, duration, 0, correlation=correlation)


def _write_trace(path):
    """One 1,000 microsecond step: a forward of 300, a backward of 500 whose engine thread recomputes one layer for
    150 and runs its inner backward for 200, an optimizer step of 100, and 100 of other host work."""
    events = [
        _event("user_annotation", "ProfilerStep#7", 0, 1000),
        _event("python_function", "nn.Module: Wrapper_0", 0, 300),
        _event("python_function", "nn.Module: DecoderLayer_3", 50, 200),
        _event("python_function", "nn.Module: Attention_3", 60, 100),
        _event("python_function", "torch/_tensor.py(600): backward", 300, 500),
        _event("cpu_op", _CHECKPOINT, 320, 350, _ENGINE),
        _event("python_function", "nn.Module: DecoderLayer_3", 330, 140, _ENGINE),
        _event("python_function", "nn.Module: Attention_3", 340, 60, _ENGINE),
        _event("cpu_op", "autograd::engine::evaluate_function: MmBackward0", 470, 200, _ENGINE),
        _event("cpu_op", "autograd::engine::evaluate_function: AddBackward0", 700, 50, _ENGINE),
        _event("user_annotation", "Optimizer.step#AdamW.step", 800, 100),
        _event("cpu_op", "aten::mm", 70, 20, **{"Input Dims": [[4, 8], [8, 16]]}),
        _launch(1, 75, _MAIN),
        _kernel(1, 80, 120),
        _launch(2, 350, _ENGINE),
        _kernel(2, 360, 40),
        _launch(3, 500, _ENGINE),
        _kernel(3, 510, 100),
        _launch(4, 710, _ENGINE),
        _kernel(4, 720, 10),
        _launch(5, 850, _MAIN),
        _kernel(5, 860, 30, name="adam"),
        _event("cuda_runtime", "cudaStreamSynchronize", 90, 5),
        # The matmul node was built by the attention's matmul in the recompute; the add node has no recorded operator.
        {"ph": "s", "cat": "fwdbwd", "name": "fwdbwd", "id": 9, "ts": 345, "tid": _ENGINE},
        {"ph": "f", "cat": "fwdbwd", "name": "fwdbwd", "id": 9, "ts": 470, "tid": _ENGINE, "bp": "e"},
    ]
    with gzip.open(path, "wt") as handle:
        json.dump({"traceEvents": events}, handle)


def test_a_step_splits_into_phases_that_add_up_and_gpu_time_follows_its_launch(tmp_path):
    trace = tmp_path / "trace.json.gz"
    _write_trace(trace)
    summary = summarize_trace(trace, layer_class="DecoderLayer", components=_COMPONENTS)
    (step,) = summary["steps"]
    assert step["host_wall_ms_by_phase"] == {
        "backward inside a layer": 0.2,
        "backward outside the checkpointed layers": 0.05,
        "backward: autograd engine between nodes": 0.1,
        "checkpoint recompute": 0.15,
        "data loading": 0.0,
        "forward": 0.3,
        "optimizer": 0.1,
        "other host work": 0.1,
        "zero_grad": 0.0,
    }
    assert round(sum(step["host_wall_ms_by_phase"].values()), 6) == step["wall_ms"] == 1.0
    assert step["gpu_ms_by_launching_phase"] == {
        "backward inside a layer": 0.1,
        "backward outside the checkpointed layers": 0.01,
        "checkpoint recompute": 0.04,
        "forward": 0.12,
        "optimizer": 0.03,
    }
    assert (step["gpu_busy_ms"], step["gpu_idle_share"], step["kernel_launches"]) == (0.3, 0.7, 5)


def test_tables_name_the_module_path_from_the_layer_and_count_recompute_calls(tmp_path):
    trace = tmp_path / "trace.json.gz"
    _write_trace(trace)
    summary = summarize_trace(trace, layer_class="DecoderLayer", components=_COMPONENTS)
    modules = {row["name"]: row for row in summary["modules_by_gpu"]}
    attention = modules["DecoderLayer > Attention"]
    assert (attention["gpu_ms"], attention["calls"], attention["recompute_calls"]) == (0.16, 2.0, 1.0)
    assert attention["host_self_ms"] == 0.16
    assert modules["DecoderLayer"]["host_self_ms"] == 0.18
    assert {row["name"]: row["gpu_ms"] for row in summary["autograd_nodes_by_gpu"]} == {
        "MmBackward0": 0.1,
        "CheckpointFunctionBackward": 0.04,
        "AddBackward0": 0.01,
    }
    assert summary["backward_by_forward_module"] == [
        {"name": "DecoderLayer > Attention", "gpu_ms": 0.1, "launches": 1.0},
        {"name": "(no forward operator recorded)", "gpu_ms": 0.01, "launches": 1.0},
    ]
    assert summary["backward_by_forward_component"] == [
        {"name": "matmul backward", "gpu_ms": 0.1, "launches": 1.0},
        {"name": "(no forward operator recorded)", "gpu_ms": 0.01, "launches": 1.0},
    ]
    assert summary["operators_by_gpu"][0] == {"name": "aten::mm [[4, 8], [8, 16]]", "gpu_ms": 0.12, "launches": 1.0}
    assert summary["kernels_by_gpu"][0] == {"name": "gemm", "gpu_ms": 0.27, "calls": 4.0}
    assert summary["syncs_by_module"][0]["name"] == "cudaStreamSynchronize in DecoderLayer > Attention"
    assert {row["name"]: (row.get("gpu_ms", 0.0), row.get("host_self_ms", 0.0)) for row in summary["components"]} == {
        "attention": (0.16, 0.16),
        "matmul backward": (0.1, 0.2),
        "other": (0.01, 0.33),
        "stepping": (0.03, 0.0),
    }


def test_a_snapshot_reports_what_is_live_at_the_peak_by_owner(tmp_path):
    def frames(*pairs):
        return [{"filename": filename, "name": name, "line": 10} for filename, name in pairs]

    forward = frames(("/x/site-packages/transformers/models/m/modeling_m.py", "forward"))
    recompute = [*forward, *frames(("/x/torch/utils/checkpoint.py", "backward"))]
    node = [*frames(("??", "torch::autograd::generated::MmBackward0::apply(variable_list&&)")), *recompute[1:]]
    history = [
        {"action": "alloc", "addr": 1, "size": 2**30, "frames": forward},
        {"action": "alloc", "addr": 2, "size": 2**29, "frames": recompute},
        {"action": "free_completed", "addr": 1, "size": 2**30},
        {"action": "alloc", "addr": 3, "size": 2**30, "frames": node},
        {"action": "alloc", "addr": 4, "size": 2**28, "frames": []},
        {"action": "free_completed", "addr": 3, "size": 2**30},
        {"action": "alloc", "addr": 5, "size": 2**20, "frames": forward},
    ]
    snapshot = tmp_path / "mem.pickle"
    snapshot.write_bytes(pickle.dumps({"device_traces": [history]}))
    summary = summarize_snapshot(snapshot)
    assert (summary["peak_recorded_gib"], summary["blocks_at_peak"]) == (1.75, 3)
    assert summary["allocating_at_peak"] == "no model frame"
    assert summary["by_owner"] == [
        {"owner": "autograd node MmBackward0", "gib": 1.0, "blocks": 1},
        {"owner": "transformers/models/m/modeling_m.py:10 forward (recompute)", "gib": 0.5, "blocks": 1},
        {"owner": "no model frame", "gib": 0.25, "blocks": 1},
    ]


def test_a_flame_graph_gives_each_frame_the_samples_it_holds_itself():
    def box(name, samples, x, y, width):
        return f'<g><title>{name} ({samples} samples, 1.00%)</title><rect x="{x}%" y="{y}" width="{width}%" height="15"/></g>'

    svg = "".join(
        [
            box("all", "1,000", 0, 20, 100),
            box("train (loop.py:5)", 900, 0, 36, 90),
            box("forward (model.py:9)", 600, 0, 52, 60),
            box("backward (tensor.py:1)", 200, 60, 52, 20),
        ]
    )
    summary = summarize_flamegraph(svg)
    assert summary["samples"] == 1000
    assert [(frame["frame"], frame["own_samples"]) for frame in summary["frames"]] == [
        ("forward (model.py:9)", 600),
        ("backward (tensor.py:1)", 200),
        ("all", 100),
        ("train (loop.py:5)", 100),
    ]
    assert summarize_flamegraph("<svg></svg>") == {"samples": 0, "frames": []}
