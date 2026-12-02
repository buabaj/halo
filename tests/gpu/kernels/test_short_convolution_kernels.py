#!/usr/bin/env python
"""Inkling 2's short-convolution kernels against an fp64 copy of the eager form, forward and backward: one to four
taps, widths on and off the column tile, rows down to one token, a padding mask, and the weight's gradient. Then a
run's repeatability, the family patch's dispatch beside upstream's forward, the warm-up's compile count and a negative
control."""

import math
from unittest import mock

import torch
import torch.nn.functional as F
from transformers.models.inkling2.modeling_inkling2 import Inkling2ShortConvolution
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopShortConvolution

from halo.kernels import short_convolution as kernels
from halo.kernels.short_convolution import short_convolution
from halo.models.families import inkling2 as family
from halo.models.families.inkling2 import apply_inkling2_patches, warm_short_convolutions
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err

DEV = "cuda"
# A kernel output or gradient holds under this or ``STOCK_ERROR_RATIO`` times what the eager form loses in the same
# dtype against fp64, whichever is larger.
FLOORS = {torch.float32: 2e-6, torch.bfloat16: 2e-3}
STOCK_ERROR_RATIO = 1.5
# What a wrongly computed output or gradient must miss the same bound by.
CONTROL_MARGIN = 10.0
# Batch, tokens, channels and taps: one token, rows shorter than the taps, a batch whose rows must not read each
# other, and Inkling-2-Mini's two widths.
SHAPES = ((1, 1, 300, 4), (3, 2, 300, 4), (2, 19, 1024, 4), (2, 130, 2304, 4), (2, 19, 300, 3), (1, 37, 300, 1))
_KERNEL_FUNCTIONS = (kernels._fwd_kernel, kernels._state_bwd_kernel, kernels._weight_bwd_kernel)


def _eager(state, weight, valid, compute_dtype, out_dtype):
    """The eager convolution, residual and scale, computed in ``compute_dtype`` and stored in ``out_dtype``."""
    taps, tokens = weight.shape[1], state.shape[1]
    residual = state.to(compute_dtype)
    masked = residual if valid is None else residual * valid[:, :, None]
    conv = F.conv1d(
        masked.transpose(1, 2), weight.to(compute_dtype).unsqueeze(1), padding=taps - 1, groups=state.shape[2]
    )[:, :, :tokens]
    return ((conv.transpose(1, 2) + residual) / math.sqrt(taps + 1)).to(out_dtype)


def _inputs(shape, state_dtype, masked: bool):
    batch, tokens, channels, taps = shape
    generator = torch.Generator(device=DEV).manual_seed(tokens * 7 + taps)
    state = torch.randn(batch, tokens, channels, generator=generator, device=DEV).to(state_dtype)
    weight = torch.randn(channels, taps, generator=generator, device=DEV)
    valid = None
    if masked:
        valid = torch.ones(batch, tokens, dtype=torch.bool, device=DEV)
        valid[0, tokens // 2 :] = False  # The first row's padded tail.
    return state, weight, valid


def _vjp(function, state, weight):
    """Output and gradients of the state and the weight for a fixed cotangent."""
    leaves = [tensor.detach().clone().requires_grad_() for tensor in (state, weight)]
    out = function(*leaves)
    cotangent = torch.randn(out.shape, generator=torch.Generator(device=DEV).manual_seed(1), device=DEV)
    return (out.detach(), *torch.autograd.grad(out, leaves, cotangent.to(out.dtype)))


def _errors(candidate, reference) -> list[float]:
    return [fro_rel_err(tensor, ref) for tensor, ref in zip(candidate, reference, strict=True)]


def _compare(shape, state_dtype, masked):
    state, weight, valid = _inputs(shape, state_dtype, masked)
    reference = _vjp(lambda *leaves: _eager(*leaves, valid, torch.float64, torch.float64), state, weight)
    stock = _errors(_vjp(lambda *leaves: _eager(*leaves, valid, torch.float32, state_dtype), state, weight), reference)
    fused = _errors(_vjp(lambda *leaves: short_convolution(*leaves, valid), state, weight), reference)
    floors = (FLOORS[state_dtype], FLOORS[state_dtype], FLOORS[torch.float32])
    bounds = [max(floor, STOCK_ERROR_RATIO * lost) for floor, lost in zip(floors, stock, strict=True)]
    return fused, bounds, (state, weight, valid), reference


def check_matches_fp64_no_worse_than_eager(state_dtype) -> None:
    for shape in SHAPES:
        for masked in (False, True):
            if masked and shape[1] < 2:
                continue  # One token leaves no tail to pad.
            fused, bounds, _, _ = _compare(shape, state_dtype, masked)
            for name, error, bound in zip(("out", "dstate", "dweight"), fused, bounds, strict=True):
                assert error <= bound, f"{name} at {shape}, {state_dtype}, masked={masked}: {error:.2e} > {bound:.2e}"


def check_runs_repeat_bitwise() -> None:
    state, weight, valid = _inputs((2, 130, 300, 4), torch.bfloat16, True)
    first, second = (_vjp(lambda *leaves: short_convolution(*leaves, valid), state, weight) for _ in range(2))
    assert all(torch.equal(a, b) for a, b in zip(first, second, strict=True))


def check_the_patch_runs_the_kernels_where_upstream_ran_the_plain_convolution() -> None:
    apply_inkling2_patches()
    # A multiple of eight, as the extension the eager forms call takes.
    channels, taps = 304, 4
    for convolution in (Inkling2ShortConvolution, Inkling2LoopShortConvolution):
        torch.manual_seed(0)
        module = convolution(channels, taps, layer_idx=0, conv_idx=2).to(DEV)
        state, _, valid = _inputs((2, 19, channels, taps), torch.bfloat16, True)
        weight = module.conv1d.weight.detach().squeeze(1)
        with mock.patch.object(family, "short_convolution", wraps=short_convolution) as fused:
            for mask in (None, valid):
                out = module(state, conv_mask=mask)
                expected = _eager(state, weight, mask, torch.float64, torch.float64)
                assert out.dtype == state.dtype and fro_rel_err(out, expected) < FLOORS[torch.bfloat16]
            assert fused.call_count == 2, f"{convolution.__name__}: the kernel path did not run"
            # A packed row, whose taps stop at each document's start, keeps the toolkit's eager form.
            module.document_positions = torch.cat([torch.arange(9), torch.arange(10)]).to(DEV).unsqueeze(0)
            packed = module(state[:1])
            module.document_positions = None
            assert fro_rel_err(packed, module(state[:1])) > FLOORS[torch.bfloat16], (
                "the packed row read across documents"
            )
            with torch.autocast(DEV, dtype=torch.bfloat16):
                module(state)
            module.cpu()(state.cpu().float())
            assert fused.call_count == 3, (
                f"{convolution.__name__}: a packed row, autocast or a CPU input ran the kernels"
            )


def check_negative_controls_fail_the_comparison() -> None:
    fused, bounds, (state, weight, valid), reference = _compare((2, 19, 300, 4), torch.float32, True)
    assert all(error <= bound for error, bound in zip(fused, bounds, strict=True))
    flipped = _errors(
        _vjp(lambda *leaves: short_convolution(leaves[0], leaves[1].flip(-1), valid), state, weight), reference
    )
    assert flipped[0] > CONTROL_MARGIN * bounds[0], f"reversed taps scored {flipped[0]:.2e} against {bounds[0]:.2e}"
    unmasked = _errors(_vjp(lambda *leaves: short_convolution(*leaves, None), state, weight), reference)
    assert unmasked[0] > CONTROL_MARGIN * bounds[0], f"a dropped mask scored {unmasked[0]:.2e} against {bounds[0]:.2e}"


def _compiled_binaries() -> int:
    device = torch.cuda.current_device()
    return sum(len(fn.device_caches[device][0]) for fn in _KERNEL_FUNCTIONS)


class _Decoder(torch.nn.Module):
    def __init__(self, convolution: torch.nn.Module, channels: int):
        super().__init__()
        self.embed = torch.nn.Embedding(8, channels, device=DEV, dtype=torch.bfloat16)
        self.convolution = convolution

    def get_input_embeddings(self):
        return self.embed


def check_no_compile_after_the_warm_up() -> None:
    channels, taps = 300, 4
    module = Inkling2LoopShortConvolution(channels, taps, layer_idx=0, conv_idx=2).to(DEV)
    for fn in _KERNEL_FUNCTIONS:
        fn.device_caches.clear()
    warm_short_convolutions(_Decoder(module, channels))
    warm = _compiled_binaries()
    assert warm > 0, "the warm-up compiled nothing"
    # Triton specializes an integer argument on divisibility by 16, so 16 tokens are in beside the odd counts.
    for shape in ((1, 16, channels, taps), (3, 37, channels, taps), (1, 4096, channels, taps)):
        for masked in (False, True):
            state, weight, valid = _inputs(shape, torch.bfloat16, masked)
            _vjp(lambda *leaves, valid=valid: short_convolution(*leaves, valid), state, weight)
    assert _compiled_binaries() == warm, f"{_compiled_binaries() - warm} binaries compiled after the warm-up"
    for fn in _KERNEL_FUNCTIONS:
        sizes = [p for p, name in zip(fn.params, fn.arg_names, strict=True) if name in ("count", "tokens", "channels")]
        assert len(sizes) == 3 and not any(p.is_constexpr for p in sizes), f"{fn.__name__} compiles per size"


@gpu_test_main(exact_world_size=1, prefix="short_convolution_kernels", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for state_dtype in (torch.bfloat16, torch.float32):
        name = f"matches_fp64_{str(state_dtype).split('.')[-1]}"
        record_check(checks, name, lambda state_dtype=state_dtype: check_matches_fp64_no_worse_than_eager(state_dtype))
    record_check(checks, "repeat_bitwise", check_runs_repeat_bitwise)
    record_check(checks, "patch_dispatch", check_the_patch_runs_the_kernels_where_upstream_ran_the_plain_convolution)
    record_check(checks, "negative_controls", check_negative_controls_fail_the_comparison)
    record_check(checks, "no_compile_after_warm_up", check_no_compile_after_the_warm_up)
    return {"checks": checks}


if __name__ == "__main__":
    run()
