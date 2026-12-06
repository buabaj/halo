"""Microbenchmarks of Inkling-2-Mini's small-operator chains at the shapes one training row gives them: transformers'
eager module against fused candidates, each timed forward and backward for the host time it takes to issue a call, the
time a call takes end to end, the kernels it launches and how far its values sit from fp64. The Triton and compiled
candidates defined here are prototypes that decided whether a chain was worth fusing in Halo. Run in the Halo image on one GPU:
``python competition/mini_profile/microbench.py --tokens 1024 16384``."""

import argparse
import json
import sys
import time
from collections.abc import Callable
from types import SimpleNamespace

import torch
import triton
import triton.language as tl
from torch.profiler import ProfilerActivity, profile
from transformers.models.inkling2_loop import modeling_inkling2_loop as mini
from triton.language.extra.libdevice import tanh

from halo.kernels.fused_glu import GluCombine

# Inkling-2-Mini's shapes and constants (its release config).
HIDDEN = 2304
EXPERT_WIDTH = 1152
TOP_K = 8
BLOCK_STATES = 4
GATE_SOFTCAP, UP_SOFTCAP = 4.0, 25.0
NORM_EPS = 1e-6

_WARMUP_CALLS = 5
_TIMED_CALLS = 30
_ROW_BLOCK = 2048


@triton.jit
def _softcapped_glu_fwd(gate_up_ptr, out_ptr, width, gate_cap, up_cap, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < width
    gate = tl.load(gate_up_ptr + row * 2 * width + cols, mask=mask).to(tl.float32)
    up = tl.load(gate_up_ptr + row * 2 * width + width + cols, mask=mask).to(tl.float32)
    out = gate_cap * tanh(gate / gate_cap) * tl.sigmoid(gate) * (up_cap * tanh(up / up_cap))
    tl.store(out_ptr + row * width + cols, out, mask=mask)


@triton.jit
def _softcapped_glu_bwd(gate_up_ptr, grad_out_ptr, grad_ptr, width, gate_cap, up_cap, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < width
    gate = tl.load(gate_up_ptr + row * 2 * width + cols, mask=mask).to(tl.float32)
    up = tl.load(gate_up_ptr + row * 2 * width + width + cols, mask=mask).to(tl.float32)
    grad_out = tl.load(grad_out_ptr + row * width + cols, mask=mask).to(tl.float32)
    gate_tanh = tanh(gate / gate_cap)
    up_tanh = tanh(up / up_cap)
    capped_gate = gate_cap * gate_tanh
    sigmoid = tl.sigmoid(gate)
    capped_up = up_cap * up_tanh
    grad_gate = (
        grad_out * capped_up * ((1.0 - gate_tanh * gate_tanh) * sigmoid + capped_gate * sigmoid * (1 - sigmoid))
    )
    grad_up = grad_out * capped_gate * sigmoid * (1.0 - up_tanh * up_tanh)
    tl.store(grad_ptr + row * 2 * width + cols, grad_gate, mask=mask)
    tl.store(grad_ptr + row * 2 * width + width + cols, grad_up, mask=mask)


class _SoftcappedGluKernel(torch.autograd.Function):
    """``softcap(gate) * sigmoid(gate) * softcap(up)`` over a packed ``[rows, 2 * width]`` buffer, in fp32 inside one
    kernel per direction, stored in the buffer's dtype."""

    @staticmethod
    def forward(ctx, gate_up):
        rows, width = gate_up.shape[0], gate_up.shape[1] // 2
        out = torch.empty((rows, width), dtype=gate_up.dtype, device=gate_up.device)
        _softcapped_glu_fwd[(rows,)](gate_up, out, width, GATE_SOFTCAP, UP_SOFTCAP, BLOCK=_ROW_BLOCK)
        ctx.save_for_backward(gate_up)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        (gate_up,) = ctx.saved_tensors
        grad = torch.empty_like(gate_up)
        _softcapped_glu_bwd[(gate_up.shape[0],)](
            gate_up, grad_out.contiguous(), grad, gate_up.shape[1] // 2, GATE_SOFTCAP, UP_SOFTCAP, BLOCK=_ROW_BLOCK
        )
        return grad


def _softcapped_glu_formula(gate_up: torch.Tensor) -> torch.Tensor:
    gate, up = gate_up.chunk(2, dim=-1)
    out_dtype = gate.dtype
    gate, up = gate.float(), up.float()
    capped = (
        torch.tanh(gate / GATE_SOFTCAP)
        * GATE_SOFTCAP
        * torch.sigmoid(gate)
        * (torch.tanh(up / UP_SOFTCAP) * UP_SOFTCAP)
    )
    return capped.to(out_dtype)


def _rms_norm_formula(x: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.rms_norm(x, (x.shape[-1],), None, NORM_EPS)


def _in_fp64(candidate: Callable, x: torch.Tensor) -> torch.Tensor:
    """The chain's value with every intermediate in fp64: the eager modules cast to fp32 inside, so the reference is
    their formula on a fp64 copy of the same stored input."""
    x = x.double()
    if candidate is _softcapped_glu_formula:
        gate, up = x.chunk(2, dim=-1)
        return (
            torch.tanh(gate / GATE_SOFTCAP)
            * GATE_SOFTCAP
            * torch.sigmoid(gate)
            * (torch.tanh(up / UP_SOFTCAP) * UP_SOFTCAP)
        )
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + NORM_EPS)


def _count_kernels(step: Callable) -> int:
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as recorded:
        step()
        torch.cuda.synchronize()
    return sum(1 for event in recorded.events() if event.device_type == torch.autograd.DeviceType.CUDA)


def _measure(candidate: Callable, x: torch.Tensor, reference: torch.Tensor, reference_grad: torch.Tensor) -> dict:
    leaf = x.clone().requires_grad_(True)
    grad_out = torch.ones_like(candidate(leaf))

    def step() -> None:
        leaf.grad = None
        candidate(leaf).backward(grad_out)

    for _ in range(_WARMUP_CALLS):
        step()
    torch.cuda.synchronize()
    started = time.perf_counter()
    for _ in range(_TIMED_CALLS):
        step()
    issued = time.perf_counter()
    torch.cuda.synchronize()
    finished = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    step()
    torch.cuda.synchronize()
    out = candidate(leaf).detach().double()
    scale = reference.abs().max().item()
    grad_scale = reference_grad.abs().max().item()
    return {
        "host_us_per_call": round((issued - started) / _TIMED_CALLS * 1e6, 1),
        "total_us_per_call": round((finished - started) / _TIMED_CALLS * 1e6, 1),
        "kernel_launches": _count_kernels(step),
        "peak_extra_mib": round((torch.cuda.max_memory_allocated() - before) / 2**20, 1),
        "max_error_vs_fp64": (out - reference).abs().max().item() / scale,
        "max_grad_error_vs_fp64": (leaf.grad.double() - reference_grad).abs().max().item() / grad_scale,
    }


def _chains(tokens: int, device: torch.device) -> list[tuple[str, torch.Tensor, Callable, dict[str, Callable]]]:
    """``(name, input, fp64 formula, candidates)`` for each chain at one row of ``tokens`` tokens."""
    generator = torch.Generator(device=device).manual_seed(0)

    def randn(*shape: int, dtype: torch.dtype, scale: float = 1.0) -> torch.Tensor:
        return (torch.randn(*shape, generator=generator, device=device) * scale).to(dtype)

    eager_glu = mini.Inkling2LoopSoftcappedSwiGLU(
        SimpleNamespace(mlp_gate_softcap=GATE_SOFTCAP, mlp_up_softcap=UP_SOFTCAP)
    )
    eager_norm = mini.Inkling2LoopUnweightedRMSNorm(eps=NORM_EPS)
    compiled_glu = torch.compile(_softcapped_glu_formula, dynamic=True, fullgraph=True)
    return [
        (
            "softcapped SwiGLU, one MoE layer call [tokens*8, 2*1152] bf16",
            # Wide enough that both softcaps bend a share of the values.
            randn(tokens * TOP_K, 2 * EXPERT_WIDTH, dtype=torch.bfloat16, scale=4.0),
            _softcapped_glu_formula,
            {
                "eager module": lambda gate_up: eager_glu(*gate_up.chunk(2, dim=-1)),
                "halo fused kernel": GluCombine.softcapped_silu(GATE_SOFTCAP, UP_SOFTCAP).packed,
                "triton kernel": _SoftcappedGluKernel.apply,
                "torch.compile": compiled_glu,
            },
        ),
        (
            "unweighted RMS norm, gate and residual inputs [1, tokens, 2304] fp32",
            randn(1, tokens, HIDDEN, dtype=torch.float32),
            _rms_norm_formula,
            {"eager module": eager_norm, "F.rms_norm": _rms_norm_formula},
        ),
        (
            "unweighted RMS norm, value projection [1, tokens, 2304] bf16",
            randn(1, tokens, HIDDEN, dtype=torch.bfloat16),
            _rms_norm_formula,
            {"eager module": eager_norm, "F.rms_norm": _rms_norm_formula},
        ),
        (
            "unweighted RMS norm, message read [1, tokens, 4, 2304] fp32",
            randn(1, tokens, BLOCK_STATES, HIDDEN, dtype=torch.float32),
            _rms_norm_formula,
            {"eager module": eager_norm, "F.rms_norm": _rms_norm_formula},
        ),
    ]


def run(token_counts: list[int]) -> list[dict]:
    device = torch.device("cuda")
    results = []
    for tokens in token_counts:
        for name, x, formula, candidates in _chains(tokens, device):
            leaf = x.double().requires_grad_(True)
            reference = _in_fp64(formula, leaf)
            reference.backward(torch.ones_like(reference))
            for candidate_name, candidate in candidates.items():
                measured = _measure(candidate, x, reference.detach(), leaf.grad)
                results.append({"tokens": tokens, "chain": name, "candidate": candidate_name, **measured})
                sys.stdout.write(json.dumps(results[-1]) + "\n")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, nargs="+", default=[1024, 16384])
    parser.add_argument("--output", help="write the results as JSON to this path")
    arguments = parser.parse_args()
    measured = run(arguments.tokens)
    if arguments.output:
        with open(arguments.output, "w") as handle:
            json.dump({"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "results": measured}, handle)
