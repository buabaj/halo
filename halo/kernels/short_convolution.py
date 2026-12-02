"""Triton kernels for Inkling 2's short convolution, CUDA only: a causal depthwise convolution over a few tokens with
its residual and scale, ``(conv(x * valid) + x) / sqrt(taps + 1)``, on the ``[batch, tokens, channels]`` states as they
lie. One launch per direction computes in fp32 and rounds once at the store, where the eager form casts, transposes
and passes fp32 copies through the convolution, a sum and a division. No program shares an output with another, so a
run is repeatable."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.kernels.hyper_connection import require_shape

# One program's tokens and channels, powers of two as ``tl.arange`` takes.
_TOKENS = 4
_COLUMNS = 512


@triton.jit
def _tile(count, channels, TOKENS: tl.constexpr, COLUMNS: tl.constexpr):
    """One program's tokens, numbered across the batch, and channels."""
    token = tl.program_id(0).to(tl.int64) * TOKENS + tl.arange(0, TOKENS)
    cols = tl.program_id(1) * COLUMNS + tl.arange(0, COLUMNS)
    in_token, in_col = token < count, cols < channels
    return (
        token,
        in_token,
        cols,
        in_col,
        token[:, None] * channels + cols[None, :],
        in_token[:, None] & in_col[None, :],
    )


# The token count changes every batch and the channel count with the layer; specialized, each value that is one or a
# multiple of sixteen would compile its own binary.
@triton.jit(do_not_specialize=["count", "tokens", "channels"])
def _fwd_kernel(
    state_ptr,
    weight_ptr,
    valid_ptr,
    out_ptr,
    count,
    tokens,
    channels,
    root,
    TAPS: tl.constexpr,
    TOKENS: tl.constexpr,
    COLUMNS: tl.constexpr,
):
    token, in_token, cols, in_col, cells, in_cell = _tile(count, channels, TOKENS, COLUMNS)
    position = token % tokens
    total = tl.load(state_ptr + cells, mask=in_cell, other=0.0).to(tl.float32)
    for tap in tl.static_range(TAPS):
        # Output t sums weight[:, tap] * x[t - lag], from its own row of the batch only.
        lag = TAPS - 1 - tap
        reaches = in_token & (position >= lag)
        source = tl.load(state_ptr + cells - lag * channels, mask=reaches[:, None] & in_col[None, :], other=0.0)
        source = source.to(tl.float32)
        if valid_ptr is not None:
            source = source * tl.load(valid_ptr + token - lag, mask=reaches, other=0).to(tl.float32)[:, None]
        weight = tl.load(weight_ptr + cols * TAPS + tap, mask=in_col, other=0.0).to(tl.float32)
        total += source * weight[None, :]
    tl.store(out_ptr + cells, (total / root).to(out_ptr.dtype.element_ty), mask=in_cell)


@triton.jit(do_not_specialize=["count", "tokens", "channels"])
def _state_bwd_kernel(
    grad_ptr,
    weight_ptr,
    valid_ptr,
    dstate_ptr,
    count,
    tokens,
    channels,
    root,
    TAPS: tl.constexpr,
    TOKENS: tl.constexpr,
    COLUMNS: tl.constexpr,
):
    token, in_token, cols, in_col, cells, in_cell = _tile(count, channels, TOKENS, COLUMNS)
    position = token % tokens
    reached = tl.zeros((TOKENS, COLUMNS), dtype=tl.float32)
    for tap in tl.static_range(TAPS):
        # Token t feeds output t + lag of its own row.
        lag = TAPS - 1 - tap
        reaches = in_token & (position + lag < tokens)
        grad = tl.load(grad_ptr + cells + lag * channels, mask=reaches[:, None] & in_col[None, :], other=0.0)
        weight = tl.load(weight_ptr + cols * TAPS + tap, mask=in_col, other=0.0).to(tl.float32)
        reached += grad.to(tl.float32) * weight[None, :]
    if valid_ptr is not None:
        reached = reached * tl.load(valid_ptr + token, mask=in_token, other=0).to(tl.float32)[:, None]
    total = reached + tl.load(grad_ptr + cells, mask=in_cell, other=0.0).to(tl.float32)
    tl.store(dstate_ptr + cells, (total / root).to(dstate_ptr.dtype.element_ty), mask=in_cell)


@triton.jit(do_not_specialize=["count", "tokens", "channels"])
def _weight_bwd_kernel(
    grad_ptr,
    state_ptr,
    valid_ptr,
    dweight_ptr,
    count,
    tokens,
    channels,
    root,
    TAPS: tl.constexpr,
    TOKENS: tl.constexpr,
    COLUMNS: tl.constexpr,
):
    # One program per block of channels and tap over every token, as these sum across the tokens.
    cols = tl.program_id(0) * COLUMNS + tl.arange(0, COLUMNS)
    in_col = cols < channels
    tap = tl.program_id(1)
    lag = TAPS - 1 - tap
    dweight = tl.zeros((TOKENS, COLUMNS), dtype=tl.float32)
    for start in range(0, count, TOKENS):
        token = start.to(tl.int64) + tl.arange(0, TOKENS)
        reaches = (token < count) & (token % tokens >= lag)
        in_cell = reaches[:, None] & in_col[None, :]
        cells = token[:, None] * channels + cols[None, :]
        source = tl.load(state_ptr + cells - lag * channels, mask=in_cell, other=0.0).to(tl.float32)
        if valid_ptr is not None:
            source = source * tl.load(valid_ptr + token - lag, mask=reaches, other=0).to(tl.float32)[:, None]
        dweight += source * tl.load(grad_ptr + cells, mask=in_cell, other=0.0).to(tl.float32)
    tl.store(dweight_ptr + cols * TAPS + tap, tl.sum(dweight, axis=0) / root, mask=in_col)


def _launch(state: torch.Tensor, weight: torch.Tensor) -> tuple[tuple[int, int], tuple, dict]:
    count, channels = state.shape[0] * state.shape[1], state.shape[2]
    grid = (triton.cdiv(count, _TOKENS), triton.cdiv(channels, _COLUMNS))
    sizes = (count, state.shape[1], channels, math.sqrt(weight.shape[1] + 1))
    return grid, sizes, {"TAPS": weight.shape[1], "TOKENS": _TOKENS, "COLUMNS": _COLUMNS}


class _ShortConvolution(torch.autograd.Function):
    @staticmethod
    def forward(ctx, state: torch.Tensor, weight: torch.Tensor, valid: torch.Tensor | None) -> torch.Tensor:
        require_shape(weight, (state.shape[2], weight.shape[1]), "weight")
        if valid is not None:
            require_shape(valid, state.shape[:2], "valid")
            valid = valid.contiguous()
        state, weight = state.contiguous(), weight.contiguous()
        out = torch.empty_like(state)
        grid, sizes, tile = _launch(state, weight)
        _fwd_kernel[grid](state, weight, valid, out, *sizes, **tile)
        ctx.save_for_backward(state, weight, valid)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        state, weight, valid = ctx.saved_tensors
        need_state, need_weight, _ = ctx.needs_input_grad
        grad_out = grad_out.contiguous()
        grid, sizes, tile = _launch(state, weight)
        dstate = dweight = None
        if need_state:
            dstate = torch.empty_like(state)
            _state_bwd_kernel[grid](grad_out, weight, valid, dstate, *sizes, **tile)
        if need_weight:
            dweight = torch.empty(weight.shape, device=weight.device, dtype=torch.float32)
            _weight_bwd_kernel[(grid[1], weight.shape[1])](grad_out, state, valid, dweight, *sizes, **tile)
            dweight = dweight.to(weight.dtype)
        return dstate, dweight, None


# Eager under torch.compile, as the kernels are already fused and, traced, the token count would become a graph input.
@torch.compiler.disable
def short_convolution(state: torch.Tensor, weight: torch.Tensor, valid: torch.Tensor | None) -> torch.Tensor:
    """``(conv(state * valid) + state) / sqrt(K + 1)`` in fp32, stored in ``state``'s dtype, for ``[batch, tokens,
    channels]`` ``state``, a ``[channels, K]`` depthwise ``weight`` whose last tap weighs the token itself, and an
    optional ``[batch, tokens]`` ``valid`` of zeros and ones. Output ``t`` reads tokens ``t - K + 1`` to ``t`` of its
    own row."""
    return _ShortConvolution.apply(state, weight, None if valid is None else valid.to(torch.uint8))


def warm_short_convolution_kernels(
    device: torch.device, state_dtype: torch.dtype, weight_dtype: torch.dtype, channels: int, taps: int
) -> None:
    """Compile the forward and both backward kernels for ``taps`` taps, with and without a padding mask. Rank-local."""
    for valid in (None, torch.ones(1, taps, device=device, dtype=torch.bool)):
        state = torch.zeros(1, taps, channels, device=device, dtype=state_dtype, requires_grad=True)
        weight = torch.zeros(channels, taps, device=device, dtype=weight_dtype, requires_grad=True)
        out = short_convolution(state, weight, valid)
        torch.autograd.grad(out, (state, weight), torch.ones_like(out))
