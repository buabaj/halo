"""Triton kernels for a sigmoid gate, CUDA only: ``states * sigmoid(gate)``, as Inkling 2 gates an attention's output
ahead of its projection. One launch per direction computes in fp32 and rounds once at the store, where the eager form
passes fp32 copies through five operators. Every element is one program's work with no atomic, so a run is
repeatable."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.kernels.hyper_connection import require_shape

# One program's elements, a power of two as ``tl.arange`` takes.
_CELLS = 4096


@triton.jit
def _gated_cells(states_ptr, gate_ptr, count, CELLS: tl.constexpr):
    cells = tl.program_id(0).to(tl.int64) * CELLS + tl.arange(0, CELLS)
    in_cell = cells < count
    states = tl.load(states_ptr + cells, mask=in_cell, other=0.0).to(tl.float32)
    gate = tl.sigmoid(tl.load(gate_ptr + cells, mask=in_cell, other=0.0).to(tl.float32))
    return cells, in_cell, states, gate


# The element count changes every batch.
@triton.jit(do_not_specialize=["count"])
def _fwd_kernel(states_ptr, gate_ptr, out_ptr, count, CELLS: tl.constexpr):
    cells, in_cell, states, gate = _gated_cells(states_ptr, gate_ptr, count, CELLS)
    tl.store(out_ptr + cells, (states * gate).to(out_ptr.dtype.element_ty), mask=in_cell)


@triton.jit(do_not_specialize=["count"])
def _bwd_kernel(grad_ptr, states_ptr, gate_ptr, dstates_ptr, dgate_ptr, count, CELLS: tl.constexpr):
    cells, in_cell, states, gate = _gated_cells(states_ptr, gate_ptr, count, CELLS)
    grad = tl.load(grad_ptr + cells, mask=in_cell, other=0.0).to(tl.float32)
    tl.store(dstates_ptr + cells, (grad * gate).to(dstates_ptr.dtype.element_ty), mask=in_cell)
    dgate = grad * states * gate * (1.0 - gate)
    tl.store(dgate_ptr + cells, dgate.to(dgate_ptr.dtype.element_ty), mask=in_cell)


class _SigmoidGate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, states: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        require_shape(gate, states.shape, "gate")
        states, gate = states.contiguous(), gate.contiguous()
        out = torch.empty_like(states)
        count = states.numel()
        _fwd_kernel[(triton.cdiv(count, _CELLS),)](states, gate, out, count, CELLS=_CELLS)
        ctx.save_for_backward(states, gate)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        states, gate = ctx.saved_tensors
        grads = (torch.empty_like(states), torch.empty_like(gate))
        count = states.numel()
        _bwd_kernel[(triton.cdiv(count, _CELLS),)](grad_out.contiguous(), states, gate, *grads, count, CELLS=_CELLS)
        return tuple(grad if needed else None for grad, needed in zip(grads, ctx.needs_input_grad, strict=True))


# Eager under torch.compile, as the kernels are already fused and, traced, the element count would become a graph input.
@torch.compiler.disable
def sigmoid_gate(states: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """``states * sigmoid(gate)`` for two tensors of one shape, computed in fp32 and stored in the dtype of
    ``states``."""
    return _SigmoidGate.apply(states, gate)


def warm_sigmoid_gate_kernels(device: torch.device, state_dtype: torch.dtype, gate_dtype: torch.dtype) -> None:
    """Compile both kernels for states of ``state_dtype`` under a gate of ``gate_dtype``. Rank-local."""
    states = torch.zeros(1, device=device, dtype=state_dtype, requires_grad=True)
    gate = torch.zeros(1, device=device, dtype=gate_dtype, requires_grad=True)
    gated = sigmoid_gate(states, gate)
    torch.autograd.grad(gated, (states, gate), torch.ones_like(gated))
