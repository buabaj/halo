"""Triton kernels for Inkling 2's attention residual, CUDA only: a position's learned queries attend over its finished
block states and the partial one, each normalized by its own RMS. One launch per direction reads the states where they
lie and in their own dtypes, where the eager form stacks, casts and normalizes them into fp32 copies the graph holds.
Every position is one program's work with no atomic, so a run is repeatable."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.kernels.hyper_connection import require_shape

# Elements of one program's ``[blocks, queries, columns]`` products and its warps, measured on H200 at Inkling-2-Mini's
# width: at 8,192 positions a 4,096-element tile on one warp runs the pair three to twenty times slower. The columns
# keep a floor, as eight blocks under three queries would otherwise pass 32 at a time.
_TILE = 1024
_MIN_COLUMNS = 128
_WARPS = 4
# Rows whose fp32 states the queries' gradient holds at once.
_QUERY_GRAD_ROWS = 4096


@triton.jit
def _row_cells(blocks, QUERIES: tl.constexpr, B_PAD: tl.constexpr, Q_PAD: tl.constexpr):
    """One position's lanes: its finished blocks, its queries, and where its ``[blocks + 1, queries]`` scalars sit, the
    partial state's after the blocks'."""
    row = tl.program_id(0).to(tl.int64)
    lane = tl.arange(0, B_PAD)
    in_lane = lane < blocks
    query = tl.arange(0, Q_PAD)
    in_query = query < QUERIES
    cells = row * (blocks + 1) * QUERIES + lane[:, None] * QUERIES + query[None, :]
    partial_cells = row * (blocks + 1) * QUERIES + blocks * QUERIES + query
    return row, lane, in_lane, query, in_query, cells, in_lane[:, None] & in_query[None, :], partial_cells


@triton.jit
def _column_cells(
    row, start, lane, in_lane, query, in_query, blocks, hidden, QUERIES: tl.constexpr, COLUMNS: tl.constexpr
):
    cols = start + tl.arange(0, COLUMNS)
    in_col = cols < hidden
    block_cells = row * blocks * hidden + lane[:, None] * hidden + cols[None, :]
    query_cells = query[:, None] * hidden + cols[None, :]
    return (
        row * hidden + cols,
        in_col,
        block_cells,
        in_lane[:, None] & in_col[None, :],
        query_cells,
        row * QUERIES * hidden + query_cells,
        in_query[:, None] & in_col[None, :],
    )


# The block count changes with the layer and the hidden size with the family; specialized, each value that is one or a
# multiple of sixteen would compile its own binary.
@triton.jit(do_not_specialize=["blocks", "hidden"])
def _fwd_kernel(
    blocks_ptr,
    partial_ptr,
    query_ptr,
    out_ptr,
    weight_ptr,
    logit_ptr,
    rstd_ptr,
    blocks,
    hidden,
    eps,
    logit_scale,
    QUERIES: tl.constexpr,
    B_PAD: tl.constexpr,
    Q_PAD: tl.constexpr,
    COLUMNS: tl.constexpr,
):
    row, lane, in_lane, query, in_query, cells, in_cell, partial_cells = _row_cells(blocks, QUERIES, B_PAD, Q_PAD)
    # Per column across the passes and reduced once at the row's end, as hyper_connection's collapse does.
    squares = tl.zeros((B_PAD, COLUMNS), dtype=tl.float32)
    dots = tl.zeros((B_PAD, Q_PAD, COLUMNS), dtype=tl.float32)
    partial_squares = tl.zeros((COLUMNS,), dtype=tl.float32)
    partial_dots = tl.zeros((Q_PAD, COLUMNS), dtype=tl.float32)
    for start in range(0, hidden, COLUMNS):
        partial_cols, in_col, block_cells, in_block, query_cells, _, in_out = _column_cells(
            row, start, lane, in_lane, query, in_query, blocks, hidden, QUERIES, COLUMNS
        )
        state = tl.load(blocks_ptr + block_cells, mask=in_block, other=0.0).to(tl.float32)
        partial = tl.load(partial_ptr + partial_cols, mask=in_col, other=0.0).to(tl.float32)
        queries = tl.load(query_ptr + query_cells, mask=in_out, other=0.0).to(tl.float32)
        squares += state * state
        dots += state[:, None, :] * queries[None, :, :]
        partial_squares += partial * partial
        partial_dots += partial[None, :] * queries
    rstd = tl.rsqrt(tl.sum(squares, axis=1) / hidden + eps)
    partial_rstd = tl.rsqrt(tl.sum(partial_squares, axis=0) / hidden + eps)
    logits = tl.sum(dots, axis=2) * rstd[:, None] * logit_scale
    partial_logits = tl.sum(partial_dots, axis=1) * partial_rstd * logit_scale
    # A lane past the finished blocks stands in the maximum as the partial state, which is always there.
    top = tl.maximum(tl.max(tl.where(in_lane[:, None], logits, partial_logits[None, :]), axis=0), partial_logits)
    shares = tl.where(in_lane[:, None], tl.exp(logits - top[None, :]), 0.0)
    partial_shares = tl.exp(partial_logits - top)
    total = tl.sum(shares, axis=0) + partial_shares
    weights = shares / total[None, :]
    partial_weights = partial_shares / total
    tl.store(weight_ptr + cells, weights, mask=in_cell)
    tl.store(weight_ptr + partial_cells, partial_weights, mask=in_query)
    tl.store(logit_ptr + cells, logits, mask=in_cell)
    tl.store(logit_ptr + partial_cells, partial_logits, mask=in_query)
    tl.store(rstd_ptr + row * (blocks + 1) + lane, rstd, mask=in_lane)
    tl.store(rstd_ptr + row * (blocks + 1) + blocks, partial_rstd)
    scaled = weights * rstd[:, None]
    partial_scaled = partial_weights * partial_rstd
    for start in range(0, hidden, COLUMNS):
        partial_cols, in_col, block_cells, in_block, _, out_cells, in_out = _column_cells(
            row, start, lane, in_lane, query, in_query, blocks, hidden, QUERIES, COLUMNS
        )
        state = tl.load(blocks_ptr + block_cells, mask=in_block, other=0.0).to(tl.float32)
        partial = tl.load(partial_ptr + partial_cols, mask=in_col, other=0.0).to(tl.float32)
        mixed = tl.sum(scaled[:, :, None] * state[:, None, :], axis=0) + partial_scaled[:, None] * partial[None, :]
        tl.store(out_ptr + out_cells, mixed, mask=in_out)


@triton.jit(do_not_specialize=["blocks", "hidden"])
def _bwd_kernel(
    grad_ptr,
    blocks_ptr,
    partial_ptr,
    query_ptr,
    weight_ptr,
    logit_ptr,
    rstd_ptr,
    dblocks_ptr,
    dpartial_ptr,
    dlogit_ptr,
    blocks,
    hidden,
    logit_scale,
    QUERIES: tl.constexpr,
    B_PAD: tl.constexpr,
    Q_PAD: tl.constexpr,
    COLUMNS: tl.constexpr,
):
    # With u = r * x a normalized state, l = scale * <u, k> its logits, w = softmax over the states and
    # out_q = sum w_q * u: for a = <dout_q, u> and dl = w * (a - sum w * a),
    # dx = r * sum_q (w_q * dout_q + scale * dl_q * k_q) - x * r^2 * sum_q (w_q * a_q + dl_q * l_q) / hidden.
    row, lane, in_lane, query, in_query, cells, in_cell, partial_cells = _row_cells(blocks, QUERIES, B_PAD, Q_PAD)
    weights = tl.load(weight_ptr + cells, mask=in_cell, other=0.0)
    partial_weights = tl.load(weight_ptr + partial_cells, mask=in_query, other=0.0)
    logits = tl.load(logit_ptr + cells, mask=in_cell, other=0.0)
    partial_logits = tl.load(logit_ptr + partial_cells, mask=in_query, other=0.0)
    rstd = tl.load(rstd_ptr + row * (blocks + 1) + lane, mask=in_lane, other=0.0)
    partial_rstd = tl.load(rstd_ptr + row * (blocks + 1) + blocks)
    pulls = tl.zeros((B_PAD, Q_PAD, COLUMNS), dtype=tl.float32)
    partial_pulls = tl.zeros((Q_PAD, COLUMNS), dtype=tl.float32)
    for start in range(0, hidden, COLUMNS):
        partial_cols, in_col, block_cells, in_block, _, out_cells, in_out = _column_cells(
            row, start, lane, in_lane, query, in_query, blocks, hidden, QUERIES, COLUMNS
        )
        state = tl.load(blocks_ptr + block_cells, mask=in_block, other=0.0).to(tl.float32)
        partial = tl.load(partial_ptr + partial_cols, mask=in_col, other=0.0).to(tl.float32)
        grad = tl.load(grad_ptr + out_cells, mask=in_out, other=0.0).to(tl.float32)
        pulls += state[:, None, :] * grad[None, :, :]
        partial_pulls += partial[None, :] * grad
    pull = tl.sum(pulls, axis=2) * rstd[:, None]
    partial_pull = tl.sum(partial_pulls, axis=1) * partial_rstd
    mean_pull = tl.sum(weights * pull, axis=0) + partial_weights * partial_pull
    dlogits = weights * (pull - mean_pull[None, :])
    partial_dlogits = partial_weights * (partial_pull - mean_pull)
    shrink = rstd * rstd * tl.sum(weights * pull + dlogits * logits, axis=1) / hidden
    partial_shrink = (
        partial_rstd * partial_rstd * tl.sum(partial_weights * partial_pull + partial_dlogits * partial_logits, axis=0)
    ) / hidden
    # The queries' gradient is these times the states, summed over every position.
    tl.store(dlogit_ptr + cells, dlogits * rstd[:, None] * logit_scale, mask=in_cell)
    tl.store(dlogit_ptr + partial_cells, partial_dlogits * partial_rstd * logit_scale, mask=in_query)
    query_pull = dlogits * logit_scale
    partial_query_pull = partial_dlogits * logit_scale
    for start in range(0, hidden, COLUMNS):
        partial_cols, in_col, block_cells, in_block, query_cells, out_cells, in_out = _column_cells(
            row, start, lane, in_lane, query, in_query, blocks, hidden, QUERIES, COLUMNS
        )
        state = tl.load(blocks_ptr + block_cells, mask=in_block, other=0.0).to(tl.float32)
        partial = tl.load(partial_ptr + partial_cols, mask=in_col, other=0.0).to(tl.float32)
        grad = tl.load(grad_ptr + out_cells, mask=in_out, other=0.0).to(tl.float32)
        queries = tl.load(query_ptr + query_cells, mask=in_out, other=0.0).to(tl.float32)
        direct = tl.sum(weights[:, :, None] * grad[None, :, :] + query_pull[:, :, None] * queries[None, :, :], axis=1)
        dstate = rstd[:, None] * direct - shrink[:, None] * state
        tl.store(dblocks_ptr + block_cells, dstate.to(dblocks_ptr.dtype.element_ty), mask=in_block)
        partial_direct = tl.sum(partial_weights[:, None] * grad + partial_query_pull[:, None] * queries, axis=0)
        dpartial = partial_rstd * partial_direct - partial_shrink * partial
        tl.store(dpartial_ptr + partial_cols, dpartial.to(dpartial_ptr.dtype.element_ty), mask=in_col)


def _launch(blocks: int, queries: int) -> dict:
    block_pad, query_pad = triton.next_power_of_2(blocks), triton.next_power_of_2(queries)
    return {
        "QUERIES": queries,
        "B_PAD": block_pad,
        "Q_PAD": query_pad,
        "COLUMNS": max(_TILE // (block_pad * query_pad), _MIN_COLUMNS),
        "num_warps": _WARPS,
    }


class _AttentionResidual(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, block_states: torch.Tensor, partial: torch.Tensor, queries: torch.Tensor, eps: float
    ) -> torch.Tensor:
        rows, hidden = partial.shape
        blocks, n_queries = block_states.shape[1], queries.shape[0]
        require_shape(block_states, (rows, blocks, hidden), "block_states")
        require_shape(queries, (n_queries, hidden), "queries")
        block_states, partial, queries = block_states.contiguous(), partial.contiguous(), queries.contiguous()
        out = torch.empty((rows, n_queries, hidden), device=partial.device, dtype=torch.float32)
        weights = torch.empty((rows, blocks + 1, n_queries), device=partial.device, dtype=torch.float32)
        logits = torch.empty_like(weights)
        rstd = torch.empty((rows, blocks + 1), device=partial.device, dtype=torch.float32)
        _fwd_kernel[(rows,)](
            block_states, partial, queries, out, weights, logits, rstd, blocks, hidden, eps, hidden**-0.5,
            **_launch(blocks, n_queries),
        )  # fmt: skip
        ctx.save_for_backward(block_states, partial, queries, weights, logits, rstd)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        block_states, partial, queries, weights, logits, rstd = ctx.saved_tensors
        rows, blocks, hidden = block_states.shape
        dblocks, dpartial = torch.empty_like(block_states), torch.empty_like(partial)
        dlogits = torch.empty_like(weights)
        _bwd_kernel[(rows,)](
            grad_out.contiguous(), block_states, partial, queries, weights, logits, rstd, dblocks, dpartial, dlogits,
            blocks, hidden, hidden**-0.5, **_launch(blocks, queries.shape[0]),
        )  # fmt: skip
        need_blocks, need_partial, need_queries, _ = ctx.needs_input_grad
        dqueries = None
        if need_queries:
            dqueries = torch.zeros(queries.shape, device=queries.device, dtype=torch.float32)
            for start in range(0, rows, _QUERY_GRAD_ROWS):
                stop = start + _QUERY_GRAD_ROWS
                states = torch.cat([block_states[start:stop].float(), partial[start:stop, None].float()], dim=1)
                dqueries += dlogits[start:stop].flatten(0, 1).T @ states.flatten(0, 1)
            dqueries = dqueries.to(queries.dtype)
        return dblocks if need_blocks else None, dpartial if need_partial else None, dqueries, None


# Eager under torch.compile, as the kernels are already fused and, traced, the row count would become a graph input.
@torch.compiler.disable
def attention_residual(
    block_states: torch.Tensor, partial: torch.Tensor, queries: torch.Tensor, eps: float
) -> torch.Tensor:
    """``softmax(u @ queries.T * H**-0.5, dim=-2).mT @ u`` in fp32, for ``u`` the ``[..., N, H]`` ``block_states`` with
    the ``[..., H]`` ``partial`` state after them, each state times ``rsqrt(mean(state^2) + eps)``. ``queries`` is
    ``[Q, H]`` and the result ``[..., Q, H]``; ``N`` is at least one."""
    hidden = partial.shape[-1]
    mixed = _AttentionResidual.apply(
        block_states.reshape(-1, block_states.shape[-2], hidden), partial.reshape(-1, hidden), queries, eps
    )
    return mixed.view(*partial.shape[:-1], queries.shape[0], hidden)


def warm_attention_residual_kernels(
    device: torch.device,
    state_dtype: torch.dtype,
    query_dtype: torch.dtype,
    most_blocks: int,
    queries: int,
    hidden: int,
    eps: float,
) -> None:
    """Compile the forward and the backward kernel for every count of finished blocks up to ``most_blocks``, in
    ``state_dtype`` with the partial state in that dtype and in fp32, for ``queries`` queries in ``query_dtype``.
    Rank-local."""
    for blocks in sorted({triton.next_power_of_2(count) for count in range(1, most_blocks + 1)}):
        for partial_dtype in dict.fromkeys((state_dtype, torch.float32)):
            inputs = (
                torch.zeros(1, blocks, hidden, device=device, dtype=state_dtype, requires_grad=True),
                torch.zeros(1, hidden, device=device, dtype=partial_dtype, requires_grad=True),
                torch.zeros(queries, hidden, device=device, dtype=query_dtype, requires_grad=True),
            )
            mixed = attention_residual(*inputs, eps)
            torch.autograd.grad(mixed, inputs, torch.ones_like(mixed))
