"""Triton kernels for Inkling-2-Mini's message gate, CUDA only: the gate's input, the hidden state and the message each
normalized by its RMS and laid side by side, and its mix, ``(1 - tanh(forget)) * hidden + tanh(gain) * message``. Each
is one launch per direction that computes in fp32 and rounds once at the store, where the eager form passes fp32 copies
through a dozen operators. Every row is one program's work with no atomic, so a run is repeatable."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra.libdevice import tanh

from halo.kernels.hyper_connection import require_shape

# One input program's columns and one mix program's elements, powers of two as ``tl.arange`` takes.
_INPUT_COLUMNS = 512
_MIX_CELLS = 4096


@triton.jit
def _row_columns(start, width, COLUMNS: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = start + tl.arange(0, COLUMNS)
    return row * width + cols, row * 2 * width + cols, cols < width


# The width changes with the family; specialized, a multiple of sixteen would compile its own binary.
@triton.jit(do_not_specialize=["width"])
def _inputs_fwd_kernel(state_ptr, message_ptr, out_ptr, rstd_ptr, width, eps, COLUMNS: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    # Per column across the passes and reduced once at the row's end.
    state_squares = tl.zeros((COLUMNS,), dtype=tl.float32)
    message_squares = tl.zeros((COLUMNS,), dtype=tl.float32)
    for start in range(0, width, COLUMNS):
        cells, _, in_col = _row_columns(start, width, COLUMNS)
        state = tl.load(state_ptr + cells, mask=in_col, other=0.0).to(tl.float32)
        message = tl.load(message_ptr + cells, mask=in_col, other=0.0).to(tl.float32)
        state_squares += state * state
        message_squares += message * message
    state_rstd = tl.rsqrt(tl.sum(state_squares, axis=0) / width + eps)
    message_rstd = tl.rsqrt(tl.sum(message_squares, axis=0) / width + eps)
    tl.store(rstd_ptr + 2 * row, state_rstd)
    tl.store(rstd_ptr + 2 * row + 1, message_rstd)
    dtype = out_ptr.dtype.element_ty
    for start in range(0, width, COLUMNS):
        cells, out_cells, in_col = _row_columns(start, width, COLUMNS)
        state = tl.load(state_ptr + cells, mask=in_col, other=0.0).to(tl.float32)
        message = tl.load(message_ptr + cells, mask=in_col, other=0.0).to(tl.float32)
        tl.store(out_ptr + out_cells, (state * state_rstd).to(dtype), mask=in_col)
        tl.store(out_ptr + out_cells + width, (message * message_rstd).to(dtype), mask=in_col)


@triton.jit(do_not_specialize=["width"])
def _inputs_bwd_kernel(
    grad_ptr, state_ptr, message_ptr, rstd_ptr, dstate_ptr, dmessage_ptr, width, COLUMNS: tl.constexpr
):
    # With y = r * x and r = rsqrt(mean(x^2) + eps): dx = r * dy - x * r^3 * mean(dy * x).
    row = tl.program_id(0).to(tl.int64)
    state_rstd = tl.load(rstd_ptr + 2 * row)
    message_rstd = tl.load(rstd_ptr + 2 * row + 1)
    state_dots = tl.zeros((COLUMNS,), dtype=tl.float32)
    message_dots = tl.zeros((COLUMNS,), dtype=tl.float32)
    for start in range(0, width, COLUMNS):
        cells, out_cells, in_col = _row_columns(start, width, COLUMNS)
        state_dots += tl.load(grad_ptr + out_cells, mask=in_col, other=0.0).to(tl.float32) * tl.load(
            state_ptr + cells, mask=in_col, other=0.0
        ).to(tl.float32)
        message_dots += tl.load(grad_ptr + out_cells + width, mask=in_col, other=0.0).to(tl.float32) * tl.load(
            message_ptr + cells, mask=in_col, other=0.0
        ).to(tl.float32)
    state_shrink = state_rstd * state_rstd * state_rstd * tl.sum(state_dots, axis=0) / width
    message_shrink = message_rstd * message_rstd * message_rstd * tl.sum(message_dots, axis=0) / width
    for start in range(0, width, COLUMNS):
        cells, out_cells, in_col = _row_columns(start, width, COLUMNS)
        state = tl.load(state_ptr + cells, mask=in_col, other=0.0).to(tl.float32)
        message = tl.load(message_ptr + cells, mask=in_col, other=0.0).to(tl.float32)
        state_grad = tl.load(grad_ptr + out_cells, mask=in_col, other=0.0).to(tl.float32)
        message_grad = tl.load(grad_ptr + out_cells + width, mask=in_col, other=0.0).to(tl.float32)
        dstate = state_grad * state_rstd - state * state_shrink
        dmessage = message_grad * message_rstd - message * message_shrink
        tl.store(dstate_ptr + cells, dstate.to(dstate_ptr.dtype.element_ty), mask=in_col)
        tl.store(dmessage_ptr + cells, dmessage.to(dmessage_ptr.dtype.element_ty), mask=in_col)


# The element count changes every batch.
@triton.jit(do_not_specialize=["count"])
def _mix_fwd_kernel(forget_ptr, gain_ptr, state_ptr, message_ptr, out_ptr, count, CELLS: tl.constexpr):
    cells = tl.program_id(0).to(tl.int64) * CELLS + tl.arange(0, CELLS)
    in_cell = cells < count
    forget = tanh(tl.load(forget_ptr + cells, mask=in_cell, other=0.0).to(tl.float32))
    gain = tanh(tl.load(gain_ptr + cells, mask=in_cell, other=0.0).to(tl.float32))
    state = tl.load(state_ptr + cells, mask=in_cell, other=0.0).to(tl.float32)
    message = tl.load(message_ptr + cells, mask=in_cell, other=0.0).to(tl.float32)
    tl.store(out_ptr + cells, (1.0 - forget) * state + gain * message, mask=in_cell)


@triton.jit(do_not_specialize=["count"])
def _mix_bwd_kernel(
    grad_ptr,
    forget_ptr,
    gain_ptr,
    state_ptr,
    message_ptr,
    dforget_ptr,
    dgain_ptr,
    dstate_ptr,
    dmessage_ptr,
    count,
    CELLS: tl.constexpr,
):
    cells = tl.program_id(0).to(tl.int64) * CELLS + tl.arange(0, CELLS)
    in_cell = cells < count
    grad = tl.load(grad_ptr + cells, mask=in_cell, other=0.0).to(tl.float32)
    forget = tanh(tl.load(forget_ptr + cells, mask=in_cell, other=0.0).to(tl.float32))
    gain = tanh(tl.load(gain_ptr + cells, mask=in_cell, other=0.0).to(tl.float32))
    state = tl.load(state_ptr + cells, mask=in_cell, other=0.0).to(tl.float32)
    message = tl.load(message_ptr + cells, mask=in_cell, other=0.0).to(tl.float32)
    dforget = -grad * state * (1.0 - forget * forget)
    dgain = grad * message * (1.0 - gain * gain)
    tl.store(dforget_ptr + cells, dforget.to(dforget_ptr.dtype.element_ty), mask=in_cell)
    tl.store(dgain_ptr + cells, dgain.to(dgain_ptr.dtype.element_ty), mask=in_cell)
    tl.store(dstate_ptr + cells, (grad * (1.0 - forget)).to(dstate_ptr.dtype.element_ty), mask=in_cell)
    tl.store(dmessage_ptr + cells, (grad * gain).to(dmessage_ptr.dtype.element_ty), mask=in_cell)


def _requested(ctx, grads: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor | None, ...]:
    return tuple(grad if needed else None for grad, needed in zip(grads, ctx.needs_input_grad, strict=False))


class _GateInputs(torch.autograd.Function):
    @staticmethod
    def forward(ctx, state: torch.Tensor, message: torch.Tensor, eps: float, dtype: torch.dtype) -> torch.Tensor:
        require_shape(message, state.shape, "message")
        state, message = state.contiguous(), message.contiguous()
        rows, width = state.shape
        out = torch.empty((rows, 2 * width), device=state.device, dtype=dtype)
        rstd = torch.empty((rows, 2), device=state.device, dtype=torch.float32)
        _inputs_fwd_kernel[(rows,)](state, message, out, rstd, width, eps, COLUMNS=_INPUT_COLUMNS)
        ctx.save_for_backward(state, message, rstd)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        state, message, rstd = ctx.saved_tensors
        grads = (torch.empty_like(state), torch.empty_like(message))
        _inputs_bwd_kernel[(state.shape[0],)](
            grad_out.contiguous(), state, message, rstd, *grads, state.shape[1], COLUMNS=_INPUT_COLUMNS
        )
        return (*_requested(ctx, grads), None, None)


class _MessageMix(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, forget: torch.Tensor, gain: torch.Tensor, state: torch.Tensor, message: torch.Tensor
    ) -> torch.Tensor:
        for name, tensor in (("gain", gain), ("hidden_states", state), ("message", message)):
            require_shape(tensor, forget.shape, name)
        forget, gain, state, message = (tensor.contiguous() for tensor in (forget, gain, state, message))
        out = torch.empty(forget.shape, device=forget.device, dtype=torch.float32)
        count = forget.numel()
        _mix_fwd_kernel[(triton.cdiv(count, _MIX_CELLS),)](forget, gain, state, message, out, count, CELLS=_MIX_CELLS)
        ctx.save_for_backward(forget, gain, state, message)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        inputs = ctx.saved_tensors
        grads = tuple(torch.empty_like(tensor) for tensor in inputs)
        count = inputs[0].numel()
        _mix_bwd_kernel[(triton.cdiv(count, _MIX_CELLS),)](
            grad_out.contiguous(), *inputs, *grads, count, CELLS=_MIX_CELLS
        )
        return _requested(ctx, grads)


# Eager under torch.compile, as the kernels are already fused and, traced, the row count would become a graph input.
@torch.compiler.disable
def message_gate_inputs(
    hidden_states: torch.Tensor, message: torch.Tensor, eps: float, dtype: torch.dtype
) -> torch.Tensor:
    """``cat([x * rsqrt(mean(x^2) + eps) for x in (hidden_states, message)], -1)`` computed in fp32 and stored in
    ``dtype``, for two ``[..., H]`` tensors. Returns ``[..., 2 * H]``."""
    width = hidden_states.shape[-1]
    out = _GateInputs.apply(hidden_states.reshape(-1, width), message.reshape(-1, width), eps, dtype)
    return out.view(*hidden_states.shape[:-1], 2 * width)


@torch.compiler.disable
def mix_message(
    forget: torch.Tensor, gain: torch.Tensor, hidden_states: torch.Tensor, message: torch.Tensor
) -> torch.Tensor:
    """``(1 - tanh(forget)) * hidden_states + tanh(gain) * message`` in fp32, for four tensors of one shape."""
    return _MessageMix.apply(forget, gain, hidden_states, message)


def warm_message_gate_kernels(
    device: torch.device,
    state_dtypes: tuple[torch.dtype, ...],
    input_dtype: torch.dtype,
    gate_dtype: torch.dtype,
    hidden: int,
    eps: float,
) -> None:
    """Compile the four kernels for a hidden state in each of ``state_dtypes`` and an fp32 message: the gate's input
    stored in ``input_dtype``, and the mix of gates in ``gate_dtype``. Rank-local."""
    for state_dtype in state_dtypes:
        state = torch.zeros(1, hidden, device=device, dtype=state_dtype, requires_grad=True)
        message = torch.zeros(1, hidden, device=device, requires_grad=True)
        inputs = message_gate_inputs(state, message, eps, input_dtype)
        torch.autograd.grad(inputs, (state, message), torch.ones_like(inputs))
        gates = [torch.zeros(1, hidden, device=device, dtype=gate_dtype, requires_grad=True) for _ in range(2)]
        mixed = mix_message(*gates, state, message)
        torch.autograd.grad(mixed, (*gates, state, message), torch.ones_like(mixed))
