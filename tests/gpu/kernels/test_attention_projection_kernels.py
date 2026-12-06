#!/usr/bin/env python
"""The kernels of Inkling 2's attention projections against fp64 copies of their eager forms, forward and backward:
the L2 clip with and without its learned scale, and the output's sigmoid gate, in the dtypes the decoder hands over.
Then a run's repeatability, the patches' dispatch against upstream's forwards, the warm-ups' compile count and a
negative control."""

import copy
from unittest import mock

import torch
from transformers.models.inkling2 import modeling_inkling2
from transformers.models.inkling2_loop import modeling_inkling2_loop

from halo.kernels import l2_clip as clip_kernels
from halo.kernels import sigmoid_gate as gate_kernels
from halo.kernels.l2_clip import l2_clip
from halo.kernels.sigmoid_gate import sigmoid_gate
from halo.models.families import inkling2 as family
from halo.models.families.inkling2 import apply_inkling2_patches, warm_l2_clips, warm_sigmoid_gates
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

DEV = "cuda"
# A kernel output or gradient holds under this or ``STOCK_ERROR_RATIO`` times what the eager form loses in the same
# dtypes against fp64, whichever is larger.
FLOORS = {torch.float32: 2e-6, torch.bfloat16: 2e-3}
STOCK_ERROR_RATIO = 1.5
# What a wrongly computed gradient must miss the same bound by.
CONTROL_MARGIN = 10.0
# Heads and width: Inkling-2-Mini's query and relative-bias vectors, and a width off the kernel's padded tile.
VECTOR_SHAPES = ((24, 128), (24, 16), (3, 20))
# Batch and tokens, down to one row and past one program's vectors.
ROW_SHAPES = ((1, 1), (2, 19), (1, 300))
# The state's dtype and the scale's, None for a key's unscaled clip: the release's scale under a run dtype and under
# fp32 masters.
CLIP_DTYPES = (
    (torch.bfloat16, torch.bfloat16),
    (torch.bfloat16, torch.float32),
    (torch.float32, torch.float32),
    (torch.bfloat16, None),
    (torch.float32, None),
)
# The attention output's dtype and the gate projection's.
GATE_DTYPES = ((torch.bfloat16, torch.bfloat16), (torch.float32, torch.float32), (torch.bfloat16, torch.float32))
_KERNEL_FUNCTIONS = (
    clip_kernels._fwd_kernel,
    clip_kernels._bwd_kernel,
    gate_kernels._fwd_kernel,
    gate_kernels._bwd_kernel,
)


def _clip_inputs(rows, heads, width, state_dtype, scale_dtype):
    """States whose norms lie on both sides of the returned threshold, one vector of zeros among them."""
    generator = torch.Generator(device=DEV).manual_seed(heads * width + rows[1])
    states = torch.randn(*rows, heads, width, generator=generator, device=DEV)
    states[0, 0, 0] = 0
    scale = None
    if scale_dtype is not None:
        scale = (1 + 0.2 * torch.randn(heads, width, generator=generator, device=DEV)).to(scale_dtype)
    return states.to(state_dtype), scale, width**0.5


def _eager_clip(states, scale, threshold, compute_dtype):
    """Upstream's clip, its fp32 steps computed in ``compute_dtype``."""
    scaled = states.to(compute_dtype) if scale is None else states.to(compute_dtype) * scale.to(compute_dtype)
    norm = torch.linalg.vector_norm(scaled, dim=-1, keepdim=True)
    return scaled * (threshold / (norm + 1e-6)).clamp(max=1.0)


def _eager_gate(states, gate, compute_dtype):
    return states.to(compute_dtype) * torch.sigmoid(gate.to(compute_dtype))


def _vjp(function, *inputs):
    """Output and gradients of the tensor inputs for a fixed cotangent."""
    leaves = [None if tensor is None else tensor.detach().clone().requires_grad_() for tensor in inputs]
    out = function(*leaves)
    cotangent = torch.randn(out.shape, generator=torch.Generator(device=DEV).manual_seed(1), device=DEV)
    present = [leaf for leaf in leaves if leaf is not None]
    return (out.detach(), *torch.autograd.grad(out, present, cotangent.to(out.dtype)))


def _errors(candidate, reference) -> list[float]:
    return [fro_rel_err(tensor, ref) for tensor, ref in zip(candidate, reference, strict=True)]


def _assert_within(label, fused, stock, dtypes) -> None:
    for index, (error, lost, dtype) in enumerate(zip(fused, stock, dtypes, strict=True)):
        bound = max(FLOORS[dtype], STOCK_ERROR_RATIO * lost)
        assert error <= bound, f"{label}, tensor {index}: {error:.2e} > {bound:.2e}"


def check_the_clip_matches_fp64_no_worse_than_eager(state_dtype, scale_dtype) -> None:
    for heads, width in VECTOR_SHAPES:
        for rows in ROW_SHAPES:
            states, scale, threshold = _clip_inputs(rows, heads, width, state_dtype, scale_dtype)
            norms = torch.linalg.vector_norm(_eager_clip(states, scale, float("inf"), torch.float64), dim=-1)
            if rows != (1, 1):
                assert (norms > threshold).any() and (norms[norms > 0] < threshold).any(), "one side of the clip"
            reference = _vjp(lambda *leaves: _eager_clip(*leaves, threshold, torch.float64), states, scale)
            stock = _vjp(lambda *leaves: _eager_clip(*leaves, threshold, torch.float32).to(state_dtype), states, scale)
            fused = _vjp(lambda *leaves: l2_clip(*leaves, threshold), states, scale)
            assert fused[0].dtype == state_dtype
            dtypes = (state_dtype, state_dtype) if scale is None else (state_dtype, state_dtype, scale_dtype)
            label = f"clip, {heads}x{width}, rows={rows}, {state_dtype} states, {scale_dtype} scale"
            _assert_within(label, _errors(fused, reference), _errors(stock, reference), dtypes)


def _gate_inputs(rows, width, state_dtype, gate_dtype):
    generator = torch.Generator(device=DEV).manual_seed(width + rows[1])
    states = torch.randn(*rows, width, generator=generator, device=DEV).to(state_dtype)
    return states, (3 * torch.randn(*rows, width, generator=generator, device=DEV)).to(gate_dtype)


def check_the_gate_matches_fp64_no_worse_than_eager(state_dtype, gate_dtype) -> None:
    for rows in ROW_SHAPES:
        for width in (3072, 300):
            states, gate = _gate_inputs(rows, width, state_dtype, gate_dtype)
            reference = _vjp(lambda *leaves: _eager_gate(*leaves, torch.float64), states, gate)
            stock = _vjp(lambda *leaves: _eager_gate(*leaves, torch.float32).to(state_dtype), states, gate)
            fused = _vjp(sigmoid_gate, states, gate)
            assert fused[0].dtype == state_dtype
            label = f"gate, H={width}, rows={rows}, {state_dtype} states, {gate_dtype} gate"
            _assert_within(
                label, _errors(fused, reference), _errors(stock, reference), (state_dtype, state_dtype, gate_dtype)
            )


def check_runs_repeat_bitwise() -> None:
    states, scale, threshold = _clip_inputs((2, 300), 24, 128, torch.bfloat16, torch.bfloat16)
    first, second = (_vjp(lambda *leaves: l2_clip(*leaves, threshold), states, scale) for _ in range(2))
    assert all(torch.equal(a, b) for a, b in zip(first, second, strict=True))
    first, second = (
        _vjp(sigmoid_gate, *_gate_inputs((2, 300), 300, torch.bfloat16, torch.bfloat16)) for _ in range(2)
    )
    assert all(torch.equal(a, b) for a, b in zip(first, second, strict=True))


def check_negative_controls_fail_the_comparison() -> None:
    states, scale, threshold = _clip_inputs((2, 19), 24, 128, torch.float32, torch.float32)
    reference = _vjp(lambda *leaves: _eager_clip(*leaves, threshold, torch.float64), states, scale)
    bound = CONTROL_MARGIN * FLOORS[torch.float32]
    loose = _errors(_vjp(lambda *leaves: l2_clip(*leaves, 1.01 * threshold), states, scale), reference)
    assert all(error > bound for error in loose), f"a 1% looser threshold scored {loose} against {bound:.2e}"

    def lost_gradients(ctx, grad_out):
        return tuple(torch.zeros_like(saved) for saved in ctx.saved_tensors)

    with mock.patch.object(clip_kernels._L2Clip, "backward", lambda ctx, grad: (*lost_gradients(ctx, grad), None)):
        broken = _errors(_vjp(lambda *leaves: l2_clip(*leaves, threshold), states, scale), reference)
    assert all(error > bound for error in broken[1:]), f"a clip's lost backward scored {broken[1:]}"
    gate_inputs = _gate_inputs((2, 19), 300, torch.float32, torch.float32)
    reference = _vjp(lambda *leaves: _eager_gate(*leaves, torch.float64), *gate_inputs)
    with mock.patch.object(gate_kernels._SigmoidGate, "backward", lost_gradients):
        broken = _errors(_vjp(sigmoid_gate, *gate_inputs), reference)
    assert all(error > bound for error in broken[1:]), f"a gate's lost backward scored {broken[1:]}"


def _tiny_model(dtype: torch.dtype = torch.float32, family_name: str = "inkling2_loop_text") -> torch.nn.Module:
    apply_inkling2_patches()
    torch.manual_seed(0)
    return tiny_family_model(TINY_MOE_FAMILIES[family_name]).to(DEV, dtype)


def _module_vjp(forward, module, *inputs):
    """A module's output and the gradients of its floating inputs and of the parameters that take one, for a fixed
    cotangent."""
    module = copy.deepcopy(module)
    leaves = [tensor.detach().clone().requires_grad_() if tensor.is_floating_point() else tensor for tensor in inputs]
    out = forward(module, *leaves)
    cotangent = torch.randn(out.shape, generator=torch.Generator(device=DEV).manual_seed(1), device=DEV)
    out.backward(cotangent.to(out.dtype))
    grads = [leaf.grad for leaf in leaves if leaf.is_floating_point()]
    return (out.detach(), *grads, *(param.grad for param in module.parameters() if param.grad is not None))


def check_the_patched_forwards_run_the_kernels_and_match_upstream(family_name: str, modeling, prefix: str) -> None:
    """Every clip and output gate of one family's tiny model, on the inputs one forward hands it: the patched forward
    runs its kernel once on CUDA and not under autocast, and agrees with upstream's eager forward there."""
    model = _tiny_model(family_name=family_name)
    patched = tuple(
        getattr(modeling, f"{prefix}{name}")
        for name in ("L2Clip", "ScaledL2Clip", "LogScaledL2Clip", "GatedOutputProjection")
    )
    captured: dict[torch.nn.Module, tuple] = {}
    hooks = [
        module.register_forward_pre_hook(lambda module, args: captured.setdefault(module, args))
        for module in model.modules()
        if isinstance(module, patched)
    ]
    input_ids = torch.randint(0, model.config.vocab_size, (2, 24), generator=torch.Generator().manual_seed(1))
    model(input_ids=input_ids.to(DEV))
    for hook in hooks:
        hook.remove()
    assert {type(module) for module in captured} == set(patched), "the forward missed a patched class"
    for module, inputs in captured.items():
        forward = type(module).forward
        with (
            mock.patch.object(family, "l2_clip", wraps=l2_clip) as clip,
            mock.patch.object(family, "sigmoid_gate", wraps=sigmoid_gate) as gate,
        ):
            fused = _module_vjp(forward, module, *inputs)
            assert clip.call_count + gate.call_count == 1, f"{type(module).__name__} did not run its kernel"
            with torch.autocast(DEV, dtype=torch.bfloat16):
                forward(module, *inputs)
            assert clip.call_count + gate.call_count == 1, "a call under autocast ran a kernel"
        # With the switch off the patched forward is upstream's, an inner clip's included.
        with mock.patch.object(family, "_KERNELS_ENABLED", False):
            stock = _module_vjp(forward, module, *inputs)
        assert len(fused) == len(stock) >= 2, f"{type(module).__name__}: {len(fused)} against {len(stock)} tensors"
        for index, error in enumerate(_errors(fused, stock)):
            assert error <= 10 * FLOORS[torch.float32], f"{type(module).__name__}, tensor {index}: {error:.2e}"


def _compiled_binaries(functions) -> int:
    device = torch.cuda.current_device()
    return sum(len(fn.device_caches[device][0]) for fn in functions)


def check_no_compile_after_the_warm_up(dtype: torch.dtype) -> None:
    model = _tiny_model(dtype)
    for fn in _KERNEL_FUNCTIONS:
        fn.device_caches.clear()
    warm_l2_clips(model)
    warm_sigmoid_gates(model)
    warm = _compiled_binaries(_KERNEL_FUNCTIONS)
    assert warm > 0, "the warm-ups compiled nothing"
    # Triton specializes an integer argument on divisibility by 16, so 16 tokens are in beside the odd count; with
    # every scale frozen, as under LoRA, and trained.
    for trained in (True, False):
        for name, parameter in model.named_parameters():
            if name.endswith(".scale"):
                parameter.requires_grad_(trained)
        for tokens in (16, 37):
            input_ids = torch.randint(0, model.config.vocab_size, (1, tokens)).to(DEV)
            model(input_ids=input_ids, labels=input_ids).loss.backward()
    compiled = _compiled_binaries(_KERNEL_FUNCTIONS) - warm
    assert compiled == 0, f"{compiled} binaries compiled after the warm-ups"
    for fn in _KERNEL_FUNCTIONS:
        sizes = [p for p, name in zip(fn.params, fn.arg_names, strict=True) if name in ("count", "heads")]
        assert sizes and all(size.do_not_specialize for size in sizes), f"{fn.__name__} compiles per size"


def check_the_clip_at_its_bound_under_its_guard_and_with_frozen_inputs() -> None:
    """Against the eager fp32 form: a vector whose ratio is exactly 1 takes the clipped gradient, as torch's clamp
    passes it at the bound; norms near the guard clip as ``threshold / (norm + 1e-6)`` says; and each input's
    gradient is the same with the other frozen."""
    width = 16
    units = torch.eye(width, device=DEV).reshape(1, width, 1, width)
    bound = 1.000001  # over 1 + 1e-6 in fp32
    fused = _vjp(lambda states: l2_clip(states, None, bound), units)
    stock = _vjp(lambda states: _eager_clip(states, None, bound, torch.float32), units)
    cotangent = torch.randn(units.shape, generator=torch.Generator(device=DEV).manual_seed(1), device=DEV)
    assert torch.equal(fused[0], units) and fro_rel_err(fused[1], stock[1]) < 1e-5
    assert fro_rel_err(fused[1], cotangent) > 0.1, "the bound passed the gradient through unclipped"
    small = 1e-6 * units
    fused = _vjp(lambda states: l2_clip(states, None, 1e-6), small)
    stock = _vjp(lambda states: _eager_clip(states, None, 1e-6, torch.float32), small)
    assert max(_errors(fused, stock)) < 1e-5 and fro_rel_err(fused[0], small) > 0.4, "the guard on the norm is lost"
    states, scale, threshold = _clip_inputs((2, 19), 24, 128, torch.float32, torch.float32)
    both = _vjp(lambda *leaves: l2_clip(*leaves, threshold), states, scale)
    frozen_scale = _vjp(lambda leaf: l2_clip(leaf, scale, threshold), states)
    frozen_states = _vjp(lambda leaf: l2_clip(states, leaf, threshold), scale)
    assert fro_rel_err(frozen_scale[1], both[1]) < 1e-6 and fro_rel_err(frozen_states[1], both[2]) < 1e-6


@gpu_test_main(exact_world_size=1, prefix="attention_projection_kernels", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for dtypes in CLIP_DTYPES:
        name = "_".join("unscaled" if dtype is None else str(dtype).split(".")[-1] for dtype in dtypes)
        record_check(
            checks,
            f"clip_matches_fp64_{name}",
            lambda dtypes=dtypes: check_the_clip_matches_fp64_no_worse_than_eager(*dtypes),
        )
    for dtypes in GATE_DTYPES:
        name = "_".join(str(dtype).split(".")[-1] for dtype in dtypes)
        record_check(
            checks,
            f"gate_matches_fp64_{name}",
            lambda dtypes=dtypes: check_the_gate_matches_fp64_no_worse_than_eager(*dtypes),
        )
    record_check(checks, "repeat_bitwise", check_runs_repeat_bitwise)
    record_check(checks, "negative_controls", check_negative_controls_fail_the_comparison)
    for family_name, modeling, prefix in (
        ("inkling2_text", modeling_inkling2, "Inkling2"),
        ("inkling2_loop_text", modeling_inkling2_loop, "Inkling2Loop"),
    ):
        record_check(
            checks,
            f"patched_forwards_{family_name}",
            lambda case=(family_name, modeling, prefix): check_the_patched_forwards_run_the_kernels_and_match_upstream(
                *case
            ),
        )
    record_check(
        checks, "bound_guard_frozen_inputs", check_the_clip_at_its_bound_under_its_guard_and_with_frozen_inputs
    )
    for dtype in (torch.float32, torch.bfloat16):
        record_check(
            checks,
            f"no_compile_after_warm_up_{str(dtype).split('.')[-1]}",
            lambda dtype=dtype: check_no_compile_after_the_warm_up(dtype),
        )
    return {"checks": checks}


if __name__ == "__main__":
    run()
