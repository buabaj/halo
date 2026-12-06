"""Microbenchmark of the ``inkling2_relative_flex`` kernel's tiles on Inkling-2-Mini's two attention shapes: one process
per tile choice, each timing the forward without a graph, the forward with one and the backward of a sliding and a full
call at every length. Changes nothing in the tree: a choice replaces the module's options in its own process.

    python competition/mini_profile/flex_tile_sweep.py <name> [--lengths 1024,8192,16384]

writes ``/mnt/halo/tile-sweep/<name>.json`` and prints, per length, each choice's cost of one step's 48 calls."""

from __future__ import annotations

import argparse
import itertools
import json
import os
import statistics
import subprocess
import sys
import time
from functools import partial
from pathlib import Path

HEADS, KV_HEADS, HEAD_DIM, EXTENT, WINDOW = 24, 8, 128, 1024, 1024
# Calls per forward: 20 sliding and 4 full layers, layers 6 to 17 run three times.
SLIDING_CALLS, FULL_CALLS = 40, 8
SHIPPED = {"BLOCK_M1": 32, "BLOCK_N1": 64, "BLOCK_M2": 64, "BLOCK_N2": 32}
TILES = (16, 32, 64, 128)
OPTIONS_ENV = "FLEX_TILE_OPTIONS"
RESULT_MARK = "__TILE_RESULT__ "
REPEATS = 7


def _choices() -> list[dict]:
    """The shipped tiles, then each backward pass's pair varied alone and the forward's pair."""
    choices = [dict(SHIPPED)]
    for m1, n1 in itertools.product(TILES, TILES):
        choices.append({**SHIPPED, "BLOCK_M1": m1, "BLOCK_N1": n1})
    for m2, n2 in itertools.product(TILES, TILES):
        choices.append({**SHIPPED, "BLOCK_M2": m2, "BLOCK_N2": n2})
    for m, n in itertools.product((32, 64, 128), (16, 32, 64)):
        choices.append({**SHIPPED, "BLOCK_M": m, "BLOCK_N": n})
    unique = []
    for choice in choices:
        if choice not in unique:
            unique.append(choice)
    return unique


def _time_choice(options: dict, lengths: list[int]) -> dict:
    import torch  # noqa: PLC0415

    import halo.models.attention.inkling2_relative_flex as flex  # noqa: PLC0415

    flex._KERNEL_OPTIONS = flex._SM90_KERNEL_OPTIONS = options
    device = torch.device("cuda")
    scaling = HEAD_DIM**-0.5

    def inputs(length: int, records_grad: bool):
        generator = torch.Generator(device=device).manual_seed(length)

        def randn(*shape, scale=1.0):
            values = torch.randn(shape, device=device, generator=generator) * scale
            return values.to(torch.bfloat16).requires_grad_(records_grad)

        return {
            "query": randn(1, HEADS, length, HEAD_DIM),
            "key": randn(1, KV_HEADS, length, HEAD_DIM),
            "value": randn(1, KV_HEADS, length, HEAD_DIM),
            "position_bias": randn(1, length, HEADS, EXTENT, scale=0.1).transpose(1, 2),
            "sinks": randn(1, HEADS, length, 1, scale=0.1),
        }

    def call(tensors, window):
        position_ids = torch.arange(tensors["query"].shape[2], device=device).unsqueeze(0)
        out, _ = flex.inkling2_relative_flex_attention(
            None,
            tensors["query"],
            tensors["key"],
            tensors["value"],
            None,
            scaling,
            sliding_window=window,
            position_bias=tensors["position_bias"],
            sinks=tensors["sinks"],
            position_ids=position_ids,
        )
        return out

    def clock(function) -> tuple[float, object]:
        torch.cuda.synchronize()
        start = time.perf_counter()
        result = function()
        torch.cuda.synchronize()
        return (time.perf_counter() - start) * 1e3, result

    timings = {}
    for length in lengths:
        for kind, window in (("sliding", WINDOW), ("full", None)):
            frozen, trained = inputs(length, False), inputs(length, True)
            samples = {"forward_no_graph": [], "forward": [], "backward": []}
            checksum = None
            run_frozen, run_trained = partial(call, frozen, window), partial(call, trained, window)
            for repeat in range(REPEATS + 2):
                with torch.no_grad():
                    no_graph, _ = clock(run_frozen)
                forward, out = clock(run_trained)
                loss = out.float().square().sum()
                backward, _ = clock(loss.backward)
                if repeat >= 2:
                    samples["forward_no_graph"].append(no_graph)
                    samples["forward"].append(forward)
                    samples["backward"].append(backward)
                    checksum = [
                        float(out.detach().float().abs().sum()),
                        float(trained["query"].grad.float().abs().sum()),
                    ]
                for tensor in trained.values():
                    tensor.grad = None
            timings[f"{kind}@{length}"] = {
                **{phase: statistics.median(values) for phase, values in samples.items()},
                "checksum": checksum,
            }
            del frozen, trained
            torch.cuda.empty_cache()
    return timings


def _step_cost(timings: dict, length: int) -> dict:
    """Milliseconds one checkpointed step spends in the kernel: every call's forward twice and its backward once."""
    cost = {}
    for phase in ("forward_no_graph", "forward", "backward"):
        cost[phase] = (
            SLIDING_CALLS * timings[f"sliding@{length}"][phase] + FULL_CALLS * timings[f"full@{length}"][phase]
        )
    cost["total"] = sum(cost.values())
    return cost


def _label(options: dict) -> str:
    return " ".join(f"{key.removeprefix('BLOCK_')}={value}" for key, value in options.items())


def _line(text: str) -> None:
    sys.stdout.write(text + "\n")
    sys.stdout.flush()


def main() -> None:
    if OPTIONS_ENV in os.environ:
        options = json.loads(os.environ[OPTIONS_ENV])
        lengths = json.loads(os.environ["FLEX_TILE_LENGTHS"])
        _line(RESULT_MARK + json.dumps(_time_choice(options, lengths)))
        return
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--lengths", default="1024,8192,16384")
    args = parser.parse_args()
    lengths = [int(length) for length in args.lengths.split(",")]
    out = Path("/mnt/halo/tile-sweep") / f"{args.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    results = []

    def best(keys: tuple[str, ...]) -> dict:
        """The fastest finished choice at 8,192 tokens among those that move only ``keys``."""
        moved = [
            r
            for r in results
            if "steps" in r and all(r["options"].get(k) == SHIPPED.get(k) for k in r["options"] if k not in keys)
        ]
        winner = min(moved, key=lambda r: r["steps"][str(lengths[len(lengths) // 2])]["total"])
        return {key: winner["options"][key] for key in keys if key in winner["options"]}

    queue = _choices()
    while queue:
        options = queue.pop(0)
        environment = {**os.environ, OPTIONS_ENV: json.dumps(options), "FLEX_TILE_LENGTHS": json.dumps(lengths)}
        started = time.monotonic()
        done = subprocess.run([sys.executable, __file__], env=environment, capture_output=True, text=True, check=False)
        marked = [line for line in done.stdout.splitlines() if line.startswith(RESULT_MARK)]
        record = {"options": options, "seconds": round(time.monotonic() - started, 1)}
        if marked:
            record["timings"] = json.loads(marked[-1].removeprefix(RESULT_MARK))
            record["steps"] = {str(length): _step_cost(record["timings"], length) for length in lengths}
            summary = "  ".join(f"{length}: {record['steps'][str(length)]['total']:.1f} ms" for length in lengths)
        else:
            record["error"] = (done.stderr or done.stdout).strip().splitlines()[-1][:300]
            summary = "failed: " + record["error"]
        results.append(record)
        out.write_text(json.dumps(results, indent=1))
        _line(f"{_label(options):46s} {summary}  ({record['seconds']} s)")
        if not queue:
            combined = {**SHIPPED, **best(("BLOCK_M1", "BLOCK_N1")), **best(("BLOCK_M2", "BLOCK_N2"))}
            for candidate in (combined, {**combined, **best(("BLOCK_M", "BLOCK_N"))}):
                if all(candidate != r["options"] for r in results) and candidate not in queue:
                    queue.append(candidate)
    shipped = results[0]
    for length in lengths:
        ranked = sorted((r for r in results if "steps" in r), key=lambda r: r["steps"][str(length)]["total"])
        base = shipped["steps"][str(length)]
        _line(
            f"\n== {length} tokens, kernel ms per step (shipped {base['total']:.1f}: forward without a graph "
            f"{base['forward_no_graph']:.1f}, forward {base['forward']:.1f}, backward {base['backward']:.1f})"
        )
        for record in ranked[:6]:
            step = record["steps"][str(length)]
            _line(
                f"  {_label(record['options']):46s} {step['total']:8.1f}  backward {step['backward']:8.1f}  "
                f"saves {base['total'] - step['total']:7.1f}"
            )


if __name__ == "__main__":
    main()
