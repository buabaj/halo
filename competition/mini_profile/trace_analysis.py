"""Read one torch profiler Chrome trace of training steps into numbers: where each step's wall time goes, how busy
the GPU is, and which modules, autograd nodes, operators and kernels the GPU and the host spend it in. A backward
kernel is also charged to the module whose forward operator built its autograd node."""

import gzip
import json
import re
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

_GPU_CATEGORIES = ("kernel", "gpu_memcpy", "gpu_memset")
_LAUNCH_CATEGORIES = ("cuda_runtime", "cuda_driver")
_STEP_PREFIX = "ProfilerStep#"
_AUTOGRAD_PREFIX = "autograd::engine::evaluate_function: "
_CHECKPOINT_NODE = f"{_AUTOGRAD_PREFIX}CheckpointFunctionBackward"
_MODULE_PREFIX = "nn.Module: "
_INSTANCE_SUFFIX = re.compile(r"_\d+$")
_SYNC_CALLS = ("cudaStreamSynchronize", "cudaDeviceSynchronize", "cudaEventSynchronize")
# The profiler joins a forward operator to the autograd node it built with a flow of this category.
_FORWARD_BACKWARD_FLOW = "fwdbwd"
_TABLE_ROWS = 150


@dataclass(frozen=True)
class _Span:
    """One complete trace event: microseconds, on one thread or GPU stream."""

    name: str
    start: float
    end: float
    tid: int
    args: dict

    @property
    def duration(self) -> float:
        return self.end - self.start


class _Nest:
    """Properly nested spans of one thread, answering which spans hold a time point, outermost first."""

    def __init__(self, spans: list[_Span]):
        self.spans = sorted(spans, key=lambda span: (span.start, -span.end))
        self.parents: list[int] = []
        stack: list[int] = []
        for index, span in enumerate(self.spans):
            while stack and self.spans[stack[-1]].end <= span.start:
                stack.pop()
            self.parents.append(stack[-1] if stack else -1)
            stack.append(index)
        self._starts = [span.start for span in self.spans]

    def ancestry(self, index: int) -> list[int]:
        """Span ``index`` and the spans around it, outermost first."""
        chain = []
        while index >= 0:
            chain.append(index)
            index = self.parents[index]
        return chain[::-1]

    def chain(self, time: float) -> list[int]:
        """Indices of the spans that hold ``time``, outermost first."""
        index = bisect_right(self._starts, time) - 1
        while index >= 0 and self.spans[index].end <= time:
            index = self.parents[index]
        return self.ancestry(index)

    def self_durations(self) -> list[float]:
        """Each span's duration less its direct children's."""
        own = [span.duration for span in self.spans]
        for index, parent in enumerate(self.parents):
            if parent >= 0:
                own[parent] -= self.spans[index].duration
        return own


def _load_events(path: Path) -> tuple[dict[str, list[_Span]], list[tuple[tuple[int, float], tuple[int, float]]]]:
    """The trace's complete events by category, and each forward-to-backward flow as the ``(thread, time)`` of the
    forward operator and of the autograd node it built."""
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as handle:
        events = json.load(handle)["traceEvents"]
    by_category: dict[str, list[_Span]] = defaultdict(list)
    flow_ends: dict[object, dict[str, tuple[int, float]]] = defaultdict(dict)
    for event in events:
        if event.get("ph") == "X" and "dur" in event:
            start, category = float(event["ts"]), event.get("cat", "")
            # A trace holds millions of Python frames, and nothing reads their arguments.
            args = {} if category == "python_function" else event.get("args", {})
            by_category[category].append(
                _Span(event["name"], start, start + float(event["dur"]), event.get("tid", 0), args)
            )
        elif event.get("cat") == _FORWARD_BACKWARD_FLOW and event.get("ph") in ("s", "f"):
            flow_ends[event["id"]][event["ph"]] = (event.get("tid", 0), float(event["ts"]))
    flows = [(ends["s"], ends["f"]) for ends in flow_ends.values() if len(ends) == 2]
    return by_category, flows


def _union_length(intervals: list[tuple[float, float]]) -> float:
    total, reach = 0.0, float("-inf")
    for start, end in sorted(intervals):
        if end > reach:
            total += end - max(start, reach)
            reach = end
    return total


def _by_thread(spans: list[_Span]) -> dict[int, _Nest]:
    threads: dict[int, list[_Span]] = defaultdict(list)
    for span in spans:
        threads[span.tid].append(span)
    return {tid: _Nest(group) for tid, group in threads.items()}


def _module_path(nest: _Nest, chain: list[int], root: re.Pattern) -> str:
    """The module classes holding a point, from the first one matching ``root`` inward, instance numbers dropped."""
    classes = [_INSTANCE_SUFFIX.sub("", nest.spans[index].name.removeprefix(_MODULE_PREFIX)) for index in chain]
    first = next((position for position, name in enumerate(classes) if root.search(name)), 0)
    return " > ".join(classes[first:]) or "(no module)"


def _top(table: dict, key: str, rows: int = _TABLE_ROWS) -> list[dict]:
    ranked = sorted(table.items(), key=lambda item: -item[1][key])[:rows]
    return [{"name": name, **{field: round(value, 3) for field, value in entry.items()}} for name, entry in ranked]


def _backward_phase(names: list[str]) -> str:
    """The phase of a point whose enclosing autograd nodes are ``names``, outermost first."""
    if _CHECKPOINT_NODE not in names:
        return "backward outside the checkpointed layers"
    return "checkpoint recompute" if names[-1] == _CHECKPOINT_NODE else "backward inside a layer"


def _component(
    rules: list[tuple[str, re.Pattern]], phase: str, module: str = "", operator: str = "", node: str = ""
) -> str:
    """The first of ``rules`` whose pattern matches ``phase=...; module=...; op=...; node=...``, else ``other``."""
    described = f"phase={phase}; module={module}; op={operator}; node={node}"
    return next((name for name, pattern in rules if pattern.search(described)), "other")


def summarize_trace(path: Path, layer_class: str, components: list[tuple[str, str]]) -> dict:
    """Per profiled step, in milliseconds: the step's wall time split into host phases that add up to it, the GPU's
    busy time and launch count, and the GPU time by the phase that launched it. Then tables, each a mean per step,
    of GPU and host time by module path (rooted at the first class matching ``layer_class``), by autograd node, by
    operator with its input shapes, by kernel, by Python frame and by CUDA runtime call. ``components`` names
    regular expressions, tried in order against a kernel's phase, module path, operator and autograd node, or
    against a module's or a node's own; the ``components`` table adds GPU time and host self time under each.
    ``backward_by_forward_module`` and ``backward_by_forward_component`` charge each kernel an autograd node launched
    to the module path of the forward operator that built the node, and to the component that path and the node's
    own name match."""
    spans, flows = _load_events(path)
    annotations = spans["user_annotation"]
    steps = sorted((span for span in annotations if span.name.startswith(_STEP_PREFIX)), key=lambda span: span.start)
    if not steps:
        raise ValueError(f"{path} holds no {_STEP_PREFIX} annotation: the profiler recorded no step")
    main_tid = steps[0].tid
    root = re.compile(layer_class)
    rules = [(name, re.compile(pattern)) for name, pattern in components]

    modules = _by_thread([span for span in spans["python_function"] if span.name.startswith(_MODULE_PREFIX)])
    frames = _by_thread([span for span in spans["python_function"] if not span.name.startswith(_MODULE_PREFIX)])
    operators = _by_thread(spans["cpu_op"])
    nodes = _by_thread([span for span in spans["cpu_op"] if span.name.startswith(_AUTOGRAD_PREFIX)])
    runtime_calls = [span for category in _LAUNCH_CATEGORIES for span in spans[category]]
    launches = {span.args["correlation"]: span for span in runtime_calls if "correlation" in span.args}
    gpu_spans = [span for category in _GPU_CATEGORIES for span in spans[category]]
    # Each autograd node span, by thread and position in its thread's nest, to where its forward operator ran.
    forward_of_node: dict[tuple[int, int], tuple[int, float]] = {}
    for forward, (node_tid, node_time) in flows:
        if node_tid in nodes and (chain := nodes[node_tid].chain(node_time)):
            forward_of_node[(node_tid, chain[-1])] = forward
    main_phases = {
        "optimizer": [span for span in annotations if span.name.startswith("Optimizer.step#")],
        "zero_grad": [span for span in annotations if span.name.startswith("Optimizer.zero_grad#")],
        "data loading": [span for span in annotations if "DataLoader" in span.name],
    }

    def within(span: _Span, step: _Span) -> bool:
        return step.start <= span.start < step.end

    def phase_of(tid: int, time: float) -> str:
        """Which part of the step the host is in at ``time`` on thread ``tid``."""
        if tid in nodes and (chain := nodes[tid].chain(time)):
            return _backward_phase([nodes[tid].spans[index].name for index in chain])
        if tid != main_tid:
            return "other threads"
        for phase, phase_spans in main_phases.items():
            if any(span.start <= time < span.end for span in phase_spans):
                return phase
        return "forward" if main_tid in modules and modules[main_tid].chain(time) else "other host work"

    per_step = []
    tables: dict[str, dict] = {
        name: defaultdict(lambda: defaultdict(float))
        for name in (
            "modules",
            "autograd_nodes",
            "operators",
            "kernels",
            "python_frames",
            "runtime_calls",
            "syncs",
            "components",
            "backward_modules",
            "backward_components",
        )
    }
    for step in steps:
        wall = step.duration
        step_gpu = [span for span in gpu_spans if within(span, step)]
        phases: dict[str, float] = defaultdict(float)
        gpu_by_phase: dict[str, float] = defaultdict(float)

        # Host wall time on the main thread. The backward call is split by what the autograd thread ran inside it.
        for nest in nodes.values():
            for index, own in enumerate(nest.self_durations()):
                span = nest.spans[index]
                if within(span, step):
                    phase = _backward_phase([nest.spans[i].name for i in nest.ancestry(index)])
                    phases[phase] += own
                    name = span.name.removeprefix(_AUTOGRAD_PREFIX)
                    node = tables["autograd_nodes"][name]
                    node["host_self_ms"] += own / 1e3
                    node["calls"] += 1
                    # A checkpoint node's own time is the layer's recompute, which its modules account for.
                    if span.name != _CHECKPOINT_NODE:
                        tables["components"][_component(rules, phase, node=name)]["host_self_ms"] += own / 1e3
        backward_wall = _union_length(
            [
                (span.start, span.end)
                for span in (frames[main_tid].spans if main_tid in frames else [])
                if within(span, step) and span.name.endswith(": backward") and "_tensor.py" in span.name
            ]
        )
        phases["backward: autograd engine between nodes"] = max(0.0, backward_wall - sum(phases.values()))
        for phase, phase_spans in main_phases.items():
            phases[phase] = _union_length([(span.start, span.end) for span in phase_spans if within(span, step)])
        if main_tid in modules:
            nest = modules[main_tid]
            phases["forward"] = _union_length(
                [
                    (span.start, span.end)
                    for index, span in enumerate(nest.spans)
                    if nest.parents[index] < 0 and within(span, step)
                ]
            )
        phases["other host work"] = max(0.0, wall - sum(phases.values()))

        # GPU time by what launched it.
        for span in step_gpu:
            launch = launches.get(span.args.get("correlation"))
            milliseconds = span.duration / 1e3
            tables["kernels"][span.name[:120]]["gpu_ms"] += milliseconds
            tables["kernels"][span.name[:120]]["calls"] += 1
            if launch is None:
                gpu_by_phase["unattributed"] += span.duration
                continue
            phase = phase_of(launch.tid, launch.start)
            gpu_by_phase[phase] += span.duration
            module_name = operator_name = node_name = ""
            if launch.tid in modules:
                nest = modules[launch.tid]
                module_name = _module_path(nest, nest.chain(launch.start), root)
                module = tables["modules"][module_name]
                module["gpu_ms"] += milliseconds
                module["launches"] += 1
            if launch.tid in nodes and (chain := nodes[launch.tid].chain(launch.start)):
                node_name = nodes[launch.tid].spans[chain[-1]].name.removeprefix(_AUTOGRAD_PREFIX)
                tables["autograd_nodes"][node_name]["gpu_ms"] += milliseconds
                if nodes[launch.tid].spans[chain[-1]].name != _CHECKPOINT_NODE:
                    built_in, built_by = "(no forward operator recorded)", "(no forward operator recorded)"
                    forward = forward_of_node.get((launch.tid, chain[-1]))
                    if forward is not None and forward[0] in modules:
                        nest = modules[forward[0]]
                        built_in = _module_path(nest, nest.chain(forward[1]), root)
                        built_by = _component(rules, "forward", built_in, node=node_name)
                    for table, key in (("backward_modules", built_in), ("backward_components", built_by)):
                        tables[table][key]["gpu_ms"] += milliseconds
                        tables[table][key]["launches"] += 1
            if launch.tid in operators and (chain := operators[launch.tid].chain(launch.start)):
                operator = operators[launch.tid].spans[chain[-1]]
                operator_name = f"{operator.name} {operator.args.get('Input Dims', '')}"[:160]
                entry = tables["operators"][operator_name]
                entry["gpu_ms"] += milliseconds
                entry["launches"] += 1
            component = tables["components"][_component(rules, phase, module_name, operator_name, node_name)]
            component["gpu_ms"] += milliseconds
            component["launches"] += 1

        # Host time by module and by Python frame, and what the host asks the CUDA runtime for.
        for tid, nest in modules.items():
            for index, own in enumerate(nest.self_durations()):
                span = nest.spans[index]
                if within(span, step):
                    module_name = _module_path(nest, nest.ancestry(index), root)
                    phase = phase_of(tid, span.start)
                    module = tables["modules"][module_name]
                    module["host_self_ms"] += own / 1e3
                    module["calls"] += 1
                    module["recompute_calls"] += phase == "checkpoint recompute"
                    tables["components"][_component(rules, phase, module_name)]["host_self_ms"] += own / 1e3
        for nest in frames.values():
            for index, own in enumerate(nest.self_durations()):
                span = nest.spans[index]
                if within(span, step):
                    frame = tables["python_frames"][span.name[-110:]]
                    frame["host_self_ms"] += own / 1e3
                    frame["calls"] += 1
        for span in runtime_calls:
            if within(span, step):
                call = tables["runtime_calls"][span.name]
                call["calls"] += 1
                call["host_ms"] += span.duration / 1e3
                if span.name in _SYNC_CALLS and span.tid in modules:
                    nest = modules[span.tid]
                    sync = tables["syncs"][f"{span.name} in {_module_path(nest, nest.chain(span.start), root)}"]
                    sync["calls"] += 1
                    sync["host_ms"] += span.duration / 1e3

        busy = _union_length([(max(span.start, step.start), min(span.end, step.end)) for span in step_gpu])
        per_step.append(
            {
                "step": step.name,
                "wall_ms": round(wall / 1e3, 2),
                "gpu_busy_ms": round(busy / 1e3, 2),
                "gpu_idle_share": round(1 - busy / wall, 4),
                "kernel_launches": sum(within(span, step) for span in spans["kernel"]),
                "gpu_copies_and_sets": sum(
                    within(span, step) for category in _GPU_CATEGORIES[1:] for span in spans[category]
                ),
                "host_wall_ms_by_phase": {phase: round(value / 1e3, 2) for phase, value in sorted(phases.items())},
                "gpu_ms_by_launching_phase": {
                    phase: round(value / 1e3, 2) for phase, value in sorted(gpu_by_phase.items())
                },
            }
        )

    for table in tables.values():
        for entry in table.values():
            for field in entry:
                entry[field] /= len(steps)
    return {
        "trace": path.name,
        "steps": per_step,
        "components": _top(tables["components"], "gpu_ms"),
        "modules_by_gpu": _top(tables["modules"], "gpu_ms"),
        "modules_by_host": _top(tables["modules"], "host_self_ms"),
        "autograd_nodes_by_gpu": _top(tables["autograd_nodes"], "gpu_ms"),
        "autograd_nodes_by_host": _top(tables["autograd_nodes"], "host_self_ms"),
        "backward_by_forward_module": _top(tables["backward_modules"], "gpu_ms"),
        "backward_by_forward_component": _top(tables["backward_components"], "gpu_ms"),
        "operators_by_gpu": _top(tables["operators"], "gpu_ms"),
        "kernels_by_gpu": _top(tables["kernels"], "gpu_ms"),
        "python_frames_by_host": _top(tables["python_frames"], "host_self_ms"),
        "runtime_calls": _top(tables["runtime_calls"], "calls"),
        "syncs_by_module": _top(tables["syncs"], "calls"),
    }
