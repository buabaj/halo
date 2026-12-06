"""Triton kernels for Inkling 2's L2 clip, CUDA only: each head vector, after an optional learned scale, shortened to a
threshold where its norm is larger. One launch per direction computes in fp32 and rounds once at the store, where the
eager form passes fp32 copies through eight operators. Every vector is one program's work with no atomic, so a run is
repeatable."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.kernels.hyper_connection import require_shape

# One program's elements, a power of two as ``tl.arange`` takes: its vectors times the padded width.
_CELLS = 4096
# Upstream's guard on the norm.
_NORM_EPS = 1e-6


@triton.jit
def _scaled_vectors(
    states_ptr,
    scale_ptr,
    count,
    heads,
    WIDTH: tl.constexpr,
    W_PAD: tl.constexpr,
    VECTORS: tl.constexpr,
    SCALED: tl.constexpr,
):
    vectors = tl.program_id(0).to(tl.int64) * VECTORS + tl.arange(0, VECTORS)
    cols = tl.arange(0, W_PAD)
    in_cell = (vectors < count)[:, None] & (cols < WIDTH)[None, :]
    cells = vectors[:, None] * WIDTH + cols[None, :]
    states = tl.load(states_ptr + cells, mask=in_cell, other=0.0).to(tl.float32)
    scale = tl.full((VECTORS, W_PAD), 1.0, dtype=tl.float32)
    if SCALED:
        scale_cells = (vectors % heads)[:, None] * WIDTH + cols[None, :]
        scale = tl.load(scale_ptr + scale_cells, mask=in_cell, other=0.0).to(tl.float32)
    return cells, in_cell, states, scale


# The vector and head counts change with the batch and the layer; specialized, a multiple of sixteen would compile
# its own binary.
@triton.jit(do_not_specialize=["count", "heads"])
def _fwd_kernel(
    states_ptr,
    scale_ptr,
    out_ptr,
    count,
    heads,
    threshold,
    eps,
    WIDTH: tl.constexpr,
    W_PAD: tl.constexpr,
    VECTORS: tl.constexpr,
    SCALED: tl.constexpr,
):
    cells, in_cell, states, scale = _scaled_vectors(states_ptr, scale_ptr, count, heads, WIDTH, W_PAD, VECTORS, SCALED)
    states = states * scale
    norm = tl.sqrt(tl.sum(states * states, axis=1))
    factor = tl.minimum(threshold / (norm + eps), 1.0)
    tl.store(out_ptr + cells, (states * factor[:, None]).to(out_ptr.dtype.element_ty), mask=in_cell)


@triton.jit(do_not_specialize=["count", "heads"])
def _bwd_kernel(
    grad_ptr,
    states_ptr,
    scale_ptr,
    dstates_ptr,
    dscale_ptr,
    count,
    heads,
    threshold,
    eps,
    WIDTH: tl.constexpr,
    W_PAD: tl.constexpr,
    VECTORS: tl.constexpr,
    SCALED: tl.constexpr,
    SCALE_GRAD: tl.constexpr,
):
    # With s = scale * x, n = |s| and r = threshold / (n + eps), a clipped vector's y = r * s gives
    # ds = r * dy - s * r * (dy . s) / ((n + eps) * n); an unclipped one passes dy through.
    cells, in_cell, states, scale = _scaled_vectors(states_ptr, scale_ptr, count, heads, WIDTH, W_PAD, VECTORS, SCALED)
    grad = tl.load(grad_ptr + cells, mask=in_cell, other=0.0).to(tl.float32)
    scaled = states * scale
    norm = tl.sqrt(tl.sum(scaled * scaled, axis=1))
    ratio = threshold / (norm + eps)
    # torch's clamp passes the gradient at its bound, and its norm none at a vector of zeros.
    clipped = (ratio <= 1.0) & (norm > 0.0)
    shrink = tl.where(clipped, ratio * tl.sum(grad * scaled, axis=1) / ((norm + eps) * norm), 0.0)
    dscaled = grad * tl.where(clipped, ratio, 1.0)[:, None] - scaled * shrink[:, None]
    tl.store(dstates_ptr + cells, (dscaled * scale).to(dstates_ptr.dtype.element_ty), mask=in_cell)
    if SCALE_GRAD:
        tl.store(dscale_ptr + cells, dscaled * states, mask=in_cell)


def _launch(states: torch.Tensor, scale: torch.Tensor | None) -> tuple[tuple, tuple, dict]:
    """A launch's grid, its ``(count, heads)`` and its constants, for ``[..., heads, width]`` states."""
    heads, width = states.shape[-2:]
    padded = triton.next_power_of_2(width)
    vectors = max(_CELLS // padded, 1)
    count = states.numel() // width
    constants = {"WIDTH": width, "W_PAD": padded, "VECTORS": vectors, "SCALED": scale is not None}
    return (triton.cdiv(count, vectors),), (count, heads), constants


class _L2Clip(torch.autograd.Function):
    @staticmethod
    def forward(ctx, states: torch.Tensor, scale: torch.Tensor | None, threshold: float) -> torch.Tensor:
        states = states.contiguous()
        if scale is not None:
            require_shape(scale, states.shape[-2:], "scale")
            scale = scale.contiguous()
        out = torch.empty_like(states)
        grid, sizes, constants = _launch(states, scale)
        _fwd_kernel[grid](states, states if scale is None else scale, out, *sizes, threshold, _NORM_EPS, **constants)
        ctx.save_for_backward(states, scale)
        ctx.threshold = threshold
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        states, scale = ctx.saved_tensors
        need_states, need_scale, _ = ctx.needs_input_grad
        dstates = torch.empty_like(states)
        # Each vector's share of the scale's gradient, summed over the vectors of a head below.
        shares = torch.empty(states.shape, device=states.device, dtype=torch.float32) if need_scale else dstates
        grid, sizes, constants = _launch(states, scale)
        _bwd_kernel[grid](
            grad_out.contiguous(),
            states,
            states if scale is None else scale,
            dstates,
            shares,
            *sizes,
            ctx.threshold,
            _NORM_EPS,
            **constants,
            SCALE_GRAD=need_scale,
        )
        dscale = shares.view(-1, *scale.shape).sum(0).to(scale.dtype) if need_scale else None
        return dstates if need_states else None, dscale, None


# Eager under torch.compile, as the kernels are already fused and, traced, the vector count would become a graph input.
@torch.compiler.disable
def l2_clip(states: torch.Tensor, scale: torch.Tensor | None, threshold: float) -> torch.Tensor:
    """``s * min(threshold / (|s| + 1e-6), 1)`` over the last dimension, with ``s = states * scale`` where a
    ``[heads, width]`` scale is given, computed in fp32 and stored in the dtype of ``[..., heads, width]`` states."""
    # A float, as an integer from a config would compile its own binary.
    return _L2Clip.apply(states, scale, float(threshold))


def warm_l2_clip_kernels(
    device: torch.device, state_dtype: torch.dtype, scale_dtype: torch.dtype | None, heads: int, width: int
) -> None:
    """Compile the kernels for ``[..., heads, width]`` states of ``state_dtype``: under a scale of ``scale_dtype``, the
    backward both with and without the scale's gradient. Rank-local."""
    states = torch.zeros(1, heads, width, device=device, dtype=state_dtype, requires_grad=True)
    if scale_dtype is None:
        clipped = l2_clip(states, None, 1.0)
        torch.autograd.grad(clipped, states, torch.ones_like(clipped))
        return
    for trained in (False, True):
        scale = torch.ones(heads, width, device=device, dtype=scale_dtype, requires_grad=trained)
        clipped = l2_clip(states, scale, 1.0)
        torch.autograd.grad(clipped, (states, scale) if trained else states, torch.ones_like(clipped))
