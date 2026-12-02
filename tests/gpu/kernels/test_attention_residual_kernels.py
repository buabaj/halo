#!/usr/bin/env python
"""Inkling 2's attention-residual kernels against an fp64 copy of the eager form, forward and backward: every count of
finished blocks the decoders build, one to four queries, the dtypes the states arrive in and the queries' gradient,
past one of its chunks of rows too.
Then a run's repeatability, the family patch's dispatch, the warm-up's compile count and a negative control."""

from types import SimpleNamespace
from unittest import mock

import torch
from transformers.models.inkling2.modeling_inkling2 import Inkling2BlockAttentionResidual

from halo.kernels import attention_residual as kernels
from halo.kernels.attention_residual import attention_residual, warm_attention_residual_kernels
from halo.models.families import inkling2 as family
from halo.models.families.inkling2 import _block_attention_residual_forward
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err

DEV = "cuda"
EPS = 1e-6
# A kernel output or gradient holds under this or ``STOCK_ERROR_RATIO`` times what the eager form loses in the same
# dtypes against fp64, whichever is larger.
FLOORS = {torch.float32: 2e-6, torch.bfloat16: 2e-3}
STOCK_ERROR_RATIO = 1.5
# What a wrongly computed gradient must miss the same bound by.
CONTROL_MARGIN = 10.0
# Finished blocks and queries: each lane padding, counts off a power of two, Inkling-2-Small's eight blocks.
LAYOUTS = ((1, 1), (2, 1), (3, 3), (4, 1), (5, 4), (8, 3))
# Hidden widths on and off the kernels' column tiles, Inkling-2-Mini's among them.
HIDDENS = (2304, 300)
# Batch and tokens, down to one row.
ROW_SHAPES = ((1, 1), (2, 19), (1, 130))
# The finished blocks' dtype and the partial state's: a decoder hands the run dtype and either it or fp32.
STATE_DTYPES = (
    (torch.bfloat16, torch.bfloat16),
    (torch.bfloat16, torch.float32),
    (torch.float32, torch.float32),
)
_KERNEL_FUNCTIONS = (kernels._fwd_kernel, kernels._bwd_kernel)


def _eager(block_states, partial, queries, compute_dtype):
    """The eager residual, its fp32 stack computed in ``compute_dtype``."""
    stacked = torch.cat([block_states, partial.unsqueeze(-2)], dim=-2).to(compute_dtype)
    stacked = stacked * torch.rsqrt(stacked.square().mean(-1, keepdim=True) + EPS)
    hidden = stacked.shape[-1]
    weights = (stacked @ queries.to(compute_dtype).T * hidden**-0.5).softmax(dim=-2)
    return weights.transpose(-1, -2) @ stacked


def _inputs(blocks, queries, hidden, rows, state_dtype, partial_dtype):
    generator = torch.Generator(device=DEV).manual_seed(blocks * 31 + queries)
    block_states = torch.randn(*rows, blocks, hidden, generator=generator, device=DEV)
    partial = torch.randn(*rows, hidden, generator=generator, device=DEV)
    block_states[0, 0, 0] = 0  # A state of zeros, as an all-padding position's.
    query = torch.randn(queries, hidden, generator=generator, device=DEV)
    return block_states.to(state_dtype), partial.to(partial_dtype), query


def _vjp(function, block_states, partial, queries):
    """Output and input gradients for a fixed cotangent."""
    leaves = [tensor.detach().clone().requires_grad_() for tensor in (block_states, partial, queries)]
    out = function(*leaves)
    cotangent = torch.randn(out.shape, generator=torch.Generator(device=DEV).manual_seed(1), device=DEV)
    return (out.detach(), *torch.autograd.grad(out, leaves, cotangent.to(out.dtype)))


def _kernel(block_states, partial, queries):
    return attention_residual(block_states, partial, queries, EPS)


def _errors(candidate, reference) -> list[float]:
    return [fro_rel_err(tensor, ref) for tensor, ref in zip(candidate, reference, strict=True)]


def _compare(blocks, queries, hidden, rows, state_dtype, partial_dtype):
    """Per output, gradient of the finished blocks, of the partial state and of the queries: the kernels' error and
    the bound it holds under."""
    inputs = _inputs(blocks, queries, hidden, rows, state_dtype, partial_dtype)
    reference = _vjp(lambda *leaves: _eager(*leaves, torch.float64), *inputs)
    stock = _errors(_vjp(lambda *leaves: _eager(*leaves, torch.float32), *inputs), reference)
    fused = _errors(_vjp(_kernel, *inputs), reference)
    floors = [FLOORS[dtype] for dtype in (torch.float32, state_dtype, partial_dtype, torch.float32)]
    bounds = [max(floor, STOCK_ERROR_RATIO * error) for floor, error in zip(floors, stock, strict=True)]
    return fused, bounds, inputs, reference


def check_matches_fp64_no_worse_than_eager(state_dtype, partial_dtype) -> None:
    for blocks, queries in LAYOUTS:
        for hidden in HIDDENS:
            for rows in ROW_SHAPES:
                fused, bounds, _, _ = _compare(blocks, queries, hidden, rows, state_dtype, partial_dtype)
                for name, error, bound in zip(("out", "dblocks", "dpartial", "dqueries"), fused, bounds, strict=True):
                    assert error <= bound, (
                        f"{name} at {blocks} blocks, {queries} queries, H={hidden}, rows={rows}, {state_dtype} and "
                        f"{partial_dtype}: {error:.2e} > {bound:.2e}"
                    )


def check_frozen_inputs_take_no_gradient() -> None:
    block_states, partial, queries = _inputs(3, 3, 300, (2, 19), torch.bfloat16, torch.float32)
    grads = []
    for function in (
        _kernel,
        lambda *leaves: _eager(*leaves, torch.float32),
        lambda *leaves: _eager(*leaves, torch.float64),
    ):
        leaf = partial.detach().clone().requires_grad_()
        out = function(block_states, leaf, queries)
        grads.append(torch.autograd.grad(out, leaf, torch.ones_like(out))[0])
    fused, stock, reference = grads
    bound = max(FLOORS[torch.float32], STOCK_ERROR_RATIO * fro_rel_err(stock, reference))
    assert fro_rel_err(fused, reference) <= bound, f"{fro_rel_err(fused, reference):.2e} > {bound:.2e}"


def check_the_queries_gradient_sums_every_chunk_of_rows() -> None:
    rows = (1, kernels._QUERY_GRAD_ROWS + 5)
    inputs = _inputs(2, 3, 300, rows, torch.bfloat16, torch.float32)
    reference = _vjp(lambda *leaves: _eager(*leaves, torch.float64), *inputs)
    stock = _errors(_vjp(lambda *leaves: _eager(*leaves, torch.float32), *inputs), reference)
    fused = _errors(_vjp(_kernel, *inputs), reference)
    bound = max(FLOORS[torch.float32], STOCK_ERROR_RATIO * stock[3])
    assert fused[3] <= bound, f"dqueries over {rows[1]} rows: {fused[3]:.2e} > {bound:.2e}"


def check_runs_repeat_bitwise() -> None:
    inputs = _inputs(3, 3, 300, (2, 130), torch.bfloat16, torch.float32)
    first, second = _vjp(_kernel, *inputs), _vjp(_kernel, *inputs)
    assert all(torch.equal(a, b) for a, b in zip(first, second, strict=True))


def _module(queries: int, hidden: int) -> torch.nn.Module:
    config = SimpleNamespace(hidden_size=hidden, _attn_implementation="eager")
    module = Inkling2BlockAttentionResidual(config, num_queries=queries).to(DEV)
    torch.nn.init.normal_(module.query, std=1.0, generator=torch.Generator(device=DEV).manual_seed(queries))
    return module


def check_the_patch_runs_the_kernels_on_cuda_with_a_finished_block() -> None:
    for queries in (1, 3):
        module = _module(queries, 300)
        block_states, partial, _ = _inputs(2, queries, 300, (2, 19), torch.bfloat16, torch.float32)
        with mock.patch.object(family, "attention_residual", wraps=attention_residual) as fused:
            outputs = _block_attention_residual_forward(module, block_states, partial)
            assert fused.call_count == 1, "the kernel path did not run"
            assert len(outputs) == queries and all(out.shape == partial.shape for out in outputs)
            expected = _eager(block_states, partial, module.query.view(queries, -1), torch.float64).unbind(-2)
            for out, want in zip(outputs, expected, strict=True):
                assert out.dtype == torch.float32 and fro_rel_err(out, want) < FLOORS[torch.float32]
            _block_attention_residual_forward(module, block_states[..., :0, :], partial)
            assert fused.call_count == 1, "a residual with no finished block ran the kernels"
            with torch.autocast(DEV, dtype=torch.bfloat16):
                _block_attention_residual_forward(module, block_states, partial)
            assert fused.call_count == 1, "a call under autocast ran the kernels"
            _block_attention_residual_forward(module.cpu(), block_states.cpu(), partial.cpu())
            assert fused.call_count == 1, "a CPU input ran the kernels"


def check_negative_controls_fail_the_comparison() -> None:
    fused, bounds, inputs, reference = _compare(3, 3, 300, (2, 19), torch.bfloat16, torch.float32)
    assert all(error <= bound for error, bound in zip(fused, bounds, strict=True))
    flipped = _errors(_vjp(_kernel, inputs[0], inputs[1], -inputs[2]), reference)
    assert flipped[0] > CONTROL_MARGIN * bounds[0], f"flipped queries scored {flipped[0]:.2e} against {bounds[0]:.2e}"

    def lost_gradients(ctx, grad_out):
        return (*(torch.zeros_like(saved) for saved in ctx.saved_tensors[:3]), None)

    with mock.patch.object(kernels._AttentionResidual, "backward", lost_gradients):
        broken = _errors(_vjp(_kernel, *inputs), reference)
    for error, bound in zip(broken[1:], bounds[1:], strict=True):
        assert error > CONTROL_MARGIN * bound, f"a lost backward scored {error:.2e} against {bound:.2e}"


def _compiled_binaries() -> int:
    device = torch.cuda.current_device()
    return sum(len(fn.device_caches[device][0]) for fn in _KERNEL_FUNCTIONS)


def check_no_compile_after_the_warm_up() -> None:
    hidden, most_blocks = 300, 8
    for fn in _KERNEL_FUNCTIONS:
        fn.device_caches.clear()
    for queries in (1, 3):
        warm_attention_residual_kernels(
            torch.device(DEV), torch.bfloat16, torch.float32, most_blocks, queries, hidden, EPS
        )
    warm = _compiled_binaries()
    assert warm > 0, "the warm-up compiled nothing"
    for queries in (1, 3):
        for blocks in range(1, most_blocks + 1):
            for partial_dtype in (torch.bfloat16, torch.float32):
                # Triton specializes an integer argument on divisibility by 16, so 16 rows are in beside the odd count.
                for rows in ((1, 16), (3, 37)):
                    _vjp(_kernel, *_inputs(blocks, queries, hidden, rows, torch.bfloat16, partial_dtype))
    assert _compiled_binaries() == warm, f"{_compiled_binaries() - warm} binaries compiled after the warm-up"
    for fn in _KERNEL_FUNCTIONS:
        sizes = [p for p, name in zip(fn.params, fn.arg_names, strict=True) if name in ("blocks", "hidden")]
        assert len(sizes) == 2 and not any(p.is_constexpr for p in sizes), f"{fn.__name__} compiles per size"


@gpu_test_main(exact_world_size=1, prefix="attention_residual_kernels", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for state_dtype, partial_dtype in STATE_DTYPES:
        name = f"matches_fp64_{str(state_dtype).split('.')[-1]}_{str(partial_dtype).split('.')[-1]}"
        record_check(
            checks,
            name,
            lambda state_dtype=state_dtype, partial_dtype=partial_dtype: check_matches_fp64_no_worse_than_eager(
                state_dtype, partial_dtype
            ),
        )
    record_check(checks, "frozen_inputs", check_frozen_inputs_take_no_gradient)
    record_check(checks, "queries_gradient_chunks", check_the_queries_gradient_sums_every_chunk_of_rows)
    record_check(checks, "repeat_bitwise", check_runs_repeat_bitwise)
    record_check(checks, "patch_dispatch", check_the_patch_runs_the_kernels_on_cuda_with_a_finished_block)
    record_check(checks, "negative_controls", check_negative_controls_fail_the_comparison)
    record_check(checks, "no_compile_after_warm_up", check_no_compile_after_the_warm_up)
    return {"checks": checks}


if __name__ == "__main__":
    run()
