"""Times Inkling 2's block attention residual at Inkling-2-Mini's shapes, forward and backward: the eager form on the
stacked fp32 states against Halo's kernels, over the counts of finished blocks a Mini forward builds and over candidate
tiles for the kernels. Run in the Halo image on one GPU: ``python competition/mini_profile/residual_bench.py --tokens 1024 8192``."""

import argparse
import json
import sys
import time

import torch
import torch.nn.functional as F

from halo.kernels import attention_residual as kernels
from halo.kernels.attention_residual import attention_residual

HIDDEN = 2304
NORM_EPS = 1e-6
_WARMUP_CALLS = 5
_TIMED_CALLS = 30


def _eager(block_states: torch.Tensor, partial: torch.Tensor, queries: torch.Tensor) -> torch.Tensor:
    stacked = torch.cat([block_states, partial.unsqueeze(-2)], dim=-2).float()
    stacked = F.rms_norm(stacked, (stacked.shape[-1],), None, NORM_EPS)
    weights = (stacked @ queries.T * stacked.shape[-1] ** -0.5).softmax(dim=-2)
    return weights.transpose(-1, -2) @ stacked


def _kernel(block_states: torch.Tensor, partial: torch.Tensor, queries: torch.Tensor) -> torch.Tensor:
    return attention_residual(block_states, partial, queries, NORM_EPS)


def _measure(function, block_states: torch.Tensor, partial: torch.Tensor, queries: torch.Tensor) -> dict:
    """Milliseconds of one forward and backward end to end, the host's share of it, and the peak above the inputs."""
    cotangent = torch.randn(*partial.shape[:-1], queries.shape[0], HIDDEN, device=partial.device)

    def step() -> None:
        block_states.grad = partial.grad = None
        function(block_states, partial, queries).backward(cotangent)

    for _ in range(_WARMUP_CALLS):
        step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    host = 0.0
    start = time.perf_counter()
    for _ in range(_TIMED_CALLS):
        issued = time.perf_counter()
        step()
        host += time.perf_counter() - issued
    torch.cuda.synchronize()
    total = time.perf_counter() - start
    return {
        "ms": round(total / _TIMED_CALLS * 1e3, 3),
        "host_ms": round(host / _TIMED_CALLS * 1e3, 3),
        "peak_gib": round((torch.cuda.max_memory_allocated() - base) / 2**30, 3),
    }


def run(token_counts: list[int], query_counts: list[int], tiles: list[int], warps: list[int]) -> list[dict]:
    results = []
    generator = torch.Generator(device="cuda").manual_seed(0)
    shapes = [
        (tokens, queries, blocks) for tokens in token_counts for queries in query_counts for blocks in (1, 2, 3, 4)
    ]
    for tokens, n_queries, blocks in shapes:
        for partial_dtype in (torch.bfloat16, torch.float32):
            block_states = torch.randn(
                1, tokens, blocks, HIDDEN, device="cuda", dtype=torch.bfloat16, generator=generator
            ).requires_grad_()
            partial = torch.randn(1, tokens, HIDDEN, device="cuda", generator=generator)
            partial = partial.to(partial_dtype).requires_grad_()
            queries = torch.randn(n_queries, HIDDEN, device="cuda", generator=generator)
            shape = {
                "tokens": tokens,
                "queries": n_queries,
                "blocks": blocks,
                "partial": str(partial_dtype).split(".")[-1],
            }
            candidates = [("eager", _eager, None, None)]
            candidates += [
                (f"kernels, tile {tile}, {warp} warps", _kernel, tile, warp) for tile in tiles for warp in warps
            ]
            for name, function, tile, warp in candidates:
                if tile is not None:
                    kernels._TILE, kernels._WARPS = tile, warp
                results.append({**shape, "candidate": name, **_measure(function, block_states, partial, queries)})
                sys.stdout.write(json.dumps(results[-1]) + "\n")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, nargs="+", default=[1024, 8192])
    parser.add_argument("--queries", type=int, nargs="+", default=[1])
    parser.add_argument("--tiles", type=int, nargs="+", default=[kernels._TILE])
    parser.add_argument("--warps", type=int, nargs="+", default=[kernels._WARPS])
    parser.add_argument("--output", help="write the results as JSON to this path")
    arguments = parser.parse_args()
    measured = run(arguments.tokens, arguments.queries, arguments.tiles, arguments.warps)
    if arguments.output:
        with open(arguments.output, "w") as handle:
            json.dump({"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "results": measured}, handle)
