#!/usr/bin/env python
"""Inkling-2-Mini's message-gate kernels against an fp64 copy of the eager gate, forward and backward: the gate's
normalized input, its mix, and the whole patched gate with its projections' gradients, in the dtypes the decoder hands
over. Then a run's repeatability, the patch's dispatch, the warm-up's compile count, a negative control, and one
checkpointed step of the tiny model against its eager step, on the family's kernels as its own warm-ups compiled
them and, under ``HALO_INKLING2_KERNELS=0``, on none of them."""

import copy
from types import SimpleNamespace
from unittest import mock

import torch
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopMessageGate

from halo.kernels import attention_residual as residual_kernels
from halo.kernels import l2_clip as clip_kernels
from halo.kernels import message_gate as kernels
from halo.kernels import short_convolution as convolution_kernels
from halo.kernels import sigmoid_gate as output_gate_kernels
from halo.kernels.attention_residual import attention_residual
from halo.kernels.l2_clip import l2_clip
from halo.kernels.message_gate import message_gate_inputs, mix_message
from halo.kernels.short_convolution import short_convolution
from halo.kernels.sigmoid_gate import sigmoid_gate
from halo.models import kernel_warmups
from halo.models.families import inkling2 as family
from halo.models.families.inkling2 import _message_gate_forward, apply_inkling2_patches, warm_message_gates
from halo.models.kernel_warmups import warm_registered_kernels
from tests.common.harness import gpu_test_main, record_check
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, excite_messages
from tests.common.numerics import fro_rel_err
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

DEV = "cuda"
EPS = 1e-6
RANK = 16
# A kernel output or gradient holds under this or ``STOCK_ERROR_RATIO`` times what the eager form loses in the same
# dtypes against fp64, whichever is larger.
FLOORS = {torch.float32: 2e-6, torch.bfloat16: 2e-3}
STOCK_ERROR_RATIO = 1.5
# What a wrongly computed gradient must miss the same bound by.
CONTROL_MARGIN = 10.0
# Hidden widths on and off the input kernel's column tile, Inkling-2-Mini's among them.
HIDDENS = (2304, 300)
# Batch and tokens, down to one row and past one mix tile.
ROW_SHAPES = ((1, 1), (2, 19), (1, 130))
# The hidden state's dtype, the down projection's and the two gate projections': a looped layer hands an fp32 state,
# and the release pins the gate projections to fp32, which a run dtype casts.
DTYPES = (
    (torch.float32, torch.bfloat16, torch.bfloat16),
    (torch.bfloat16, torch.bfloat16, torch.bfloat16),
    (torch.float32, torch.float32, torch.float32),
    (torch.float32, torch.bfloat16, torch.float32),
)
# Every kernel a patched Inkling-2-Mini forward launches.
_FAMILY_KERNEL_FUNCTIONS = (
    residual_kernels._fwd_kernel,
    residual_kernels._bwd_kernel,
    convolution_kernels._fwd_kernel,
    convolution_kernels._state_bwd_kernel,
    convolution_kernels._weight_bwd_kernel,
    kernels._inputs_fwd_kernel,
    kernels._inputs_bwd_kernel,
    kernels._mix_fwd_kernel,
    kernels._mix_bwd_kernel,
    clip_kernels._fwd_kernel,
    clip_kernels._bwd_kernel,
    output_gate_kernels._fwd_kernel,
    output_gate_kernels._bwd_kernel,
)
# The tiny model's step on the kernels against its eager step on CPU, both fp32.
MODEL_LOSS_TOL = 1e-5
MODEL_GRAD_TOL = 1e-3
_KERNEL_FUNCTIONS = (
    kernels._inputs_fwd_kernel,
    kernels._inputs_bwd_kernel,
    kernels._mix_fwd_kernel,
    kernels._mix_bwd_kernel,
)


def _gate(hidden: int, input_dtype: torch.dtype, gate_dtype: torch.dtype) -> torch.nn.Module:
    config = SimpleNamespace(hidden_size=hidden, rms_norm_eps=EPS, loop_gate_rank=RANK)
    torch.manual_seed(hidden)
    module = Inkling2LoopMessageGate(config).to(DEV, gate_dtype)
    module.down_proj.to(input_dtype)
    return module


def _inputs(hidden: int, rows: tuple[int, int], state_dtype: torch.dtype):
    generator = torch.Generator(device=DEV).manual_seed(hidden + rows[1])
    state = torch.randn(*rows, hidden, generator=generator, device=DEV)
    message = torch.randn(*rows, hidden, generator=generator, device=DEV)
    if rows != (1, 1):
        state[0, 0] = 0  # A state of zeros, as an all-padding position's.
    return state.to(state_dtype), message


def _eager_inputs(state, message, compute_dtype, dtype):
    normalized = [
        x.to(compute_dtype) * torch.rsqrt(x.to(compute_dtype).square().mean(-1, keepdim=True) + EPS)
        for x in (state, message)
    ]
    return torch.cat(normalized, dim=-1).to(dtype)


def _eager_mix(forget, gain, state, message, compute_dtype):
    forget, gain, state, message = (tensor.to(compute_dtype) for tensor in (forget, gain, state, message))
    return (1 - torch.tanh(forget)) * state + torch.tanh(gain) * message


def _vjp(function, *inputs):
    """Output and input gradients for a fixed cotangent."""
    leaves = [tensor.detach().clone().requires_grad_() for tensor in inputs]
    out = function(*leaves)
    cotangent = torch.randn(out.shape, generator=torch.Generator(device=DEV).manual_seed(1), device=DEV)
    return (out.detach(), *torch.autograd.grad(out, leaves, cotangent.to(out.dtype)))


def _errors(candidate, reference) -> list[float]:
    return [fro_rel_err(tensor, ref) for tensor, ref in zip(candidate, reference, strict=True)]


def _assert_within(label, fused, stock, dtypes) -> None:
    for index, (error, lost, dtype) in enumerate(zip(fused, stock, dtypes, strict=True)):
        bound = max(FLOORS[dtype], STOCK_ERROR_RATIO * lost)
        assert error <= bound, f"{label}, tensor {index}: {error:.2e} > {bound:.2e}"


def check_functions_match_fp64_no_worse_than_eager(state_dtype, input_dtype, gate_dtype) -> None:
    for hidden in HIDDENS:
        for rows in ROW_SHAPES:
            label = f"H={hidden}, rows={rows}, {state_dtype} state, {input_dtype} input, {gate_dtype} gates"
            state, message = _inputs(hidden, rows, state_dtype)
            reference = _vjp(lambda *leaves: _eager_inputs(*leaves, torch.float64, torch.float64), state, message)
            stock = _vjp(lambda *leaves: _eager_inputs(*leaves, torch.float32, input_dtype), state, message)
            fused = _vjp(lambda *leaves: message_gate_inputs(*leaves, EPS, input_dtype), state, message)
            dtypes = (input_dtype, state_dtype, torch.float32)
            _assert_within(f"inputs, {label}", _errors(fused, reference), _errors(stock, reference), dtypes)
            generator = torch.Generator(device=DEV).manual_seed(7)
            gates = [torch.randn(*rows, hidden, generator=generator, device=DEV).to(gate_dtype) for _ in range(2)]
            reference = _vjp(lambda *leaves: _eager_mix(*leaves, torch.float64), *gates, state, message)
            stock = _vjp(lambda *leaves: _eager_mix(*leaves, torch.float32), *gates, state, message)
            fused = _vjp(mix_message, *gates, state, message)
            dtypes = (torch.float32, gate_dtype, gate_dtype, state_dtype, torch.float32)
            _assert_within(f"mix, {label}", _errors(fused, reference), _errors(stock, reference), dtypes)


def _eager_gate(module, state, message, compute_dtype):
    """The eager gate, its fp32 steps computed in ``compute_dtype``."""
    inputs = _eager_inputs(state, message, compute_dtype, module.down_proj.weight.dtype)
    gates = module.down_proj(inputs).to(compute_dtype)
    forget = module.forget_gate_proj(gates.to(module.forget_gate_proj.weight.dtype))
    gain = module.message_gate_proj(gates.to(module.message_gate_proj.weight.dtype))
    return _eager_mix(forget, gain, state, message, compute_dtype)


def _gate_vjp(function, module, state, message):
    """A gate's output, input gradients and parameter gradients for a fixed cotangent."""
    module = copy.deepcopy(module)
    leaves = [tensor.detach().clone().requires_grad_() for tensor in (state, message)]
    out = function(module, *leaves)
    cotangent = torch.randn(out.shape, generator=torch.Generator(device=DEV).manual_seed(1), device=DEV)
    out.backward(cotangent.to(out.dtype))
    return (out.detach(), *(leaf.grad for leaf in leaves), *(param.grad for param in module.parameters()))


def check_the_patched_gate_matches_its_fp64_copy(state_dtype, input_dtype, gate_dtype) -> None:
    for hidden in HIDDENS:
        module = _gate(hidden, input_dtype, gate_dtype)
        state, message = _inputs(hidden, (2, 19), state_dtype)
        # A looped layer hands its messages as slices of their stack.
        message = torch.stack([message, -message], dim=-2).unbind(-2)[0]
        with mock.patch.object(family, "mix_message", wraps=mix_message) as fused_mix:
            fused = _gate_vjp(_message_gate_forward, module, state, message)
            assert fused_mix.call_count == 1, "the kernel path did not run"
            with torch.autocast(DEV, dtype=torch.bfloat16):
                _message_gate_forward(module, state, message)
            _message_gate_forward(copy.deepcopy(module).cpu(), state.cpu(), message.cpu())
            assert fused_mix.call_count == 1, "a call under autocast or a CPU input ran the kernels"
        reference = _gate_vjp(
            lambda gate, *leaves: _eager_gate(gate, *leaves, torch.float64),
            copy.deepcopy(module).double(),
            state,
            message,
        )
        stock = _gate_vjp(lambda gate, *leaves: _eager_gate(gate, *leaves, torch.float32), module, state, message)
        dtypes = (torch.float32, state_dtype, torch.float32, input_dtype, gate_dtype, gate_dtype)
        label = f"gate, H={hidden}, {state_dtype} state, {input_dtype} input, {gate_dtype} gates"
        _assert_within(label, _errors(fused, reference), _errors(stock, reference), dtypes)


def check_runs_repeat_bitwise() -> None:
    module = _gate(300, torch.bfloat16, torch.bfloat16)
    state, message = _inputs(300, (2, 130), torch.float32)
    first, second = (_gate_vjp(_message_gate_forward, module, state, message) for _ in range(2))
    assert all(torch.equal(a, b) for a, b in zip(first, second, strict=True))


def check_negative_controls_fail_the_comparison() -> None:
    state, message = _inputs(300, (2, 19), torch.float32)
    generator = torch.Generator(device=DEV).manual_seed(7)
    gates = [torch.randn(2, 19, 300, generator=generator, device=DEV) for _ in range(2)]
    reference = _vjp(lambda *leaves: _eager_mix(*leaves, torch.float64), *gates, state, message)
    bound = CONTROL_MARGIN * FLOORS[torch.float32]
    swapped = _errors(_vjp(mix_message, gates[1], gates[0], state, message), reference)
    assert swapped[0] > bound, f"swapped gates scored {swapped[0]:.2e} against {bound:.2e}"

    def lost_gradients(ctx, grad_out):
        return tuple(torch.zeros_like(saved) for saved in ctx.saved_tensors)

    with mock.patch.object(kernels._MessageMix, "backward", lost_gradients):
        broken = _errors(_vjp(mix_message, *gates, state, message), reference)
    assert all(error > bound for error in broken[1:]), f"a lost backward scored {broken[1:]}"


def _compiled_binaries(functions) -> int:
    device = torch.cuda.current_device()
    return sum(len(fn.device_caches[device][0]) for fn in functions)


def _clear_kernel_caches(functions) -> None:
    for fn in functions:
        fn.device_caches.clear()


def check_no_compile_after_the_warm_up() -> None:
    hidden = 300
    # The release's layout: a run-dtype down projection in front of fp32 gate projections.
    module = _gate(hidden, torch.bfloat16, torch.float32)
    _clear_kernel_caches(_KERNEL_FUNCTIONS)
    warm_message_gates(torch.nn.ModuleList([module]))
    warm = _compiled_binaries(_KERNEL_FUNCTIONS)
    assert warm > 0, "the warm-up compiled nothing"
    # Triton specializes an integer argument on divisibility by 16, so 16 rows are in beside the odd count.
    for rows in ((1, 16), (3, 37), (1, 4096)):
        _gate_vjp(_message_gate_forward, module, *_inputs(hidden, rows, torch.float32))
    compiled = _compiled_binaries(_KERNEL_FUNCTIONS) - warm
    assert compiled == 0, f"{compiled} binaries compiled after the warm-up"
    for fn in _KERNEL_FUNCTIONS:
        sizes = [p for p, name in zip(fn.params, fn.arg_names, strict=True) if name in ("width", "count")]
        assert len(sizes) == 1 and not sizes[0].is_constexpr, f"{fn.__name__} compiles per size"


def _model_step(model, input_ids):
    """Loss, gradients and how often each kernel entry ran in one reentrant-checkpointed step."""
    model.zero_grad()
    input_ids = input_ids.to(model.device)
    with (
        mock.patch.object(family, "attention_residual", wraps=attention_residual) as residual,
        mock.patch.object(family, "mix_message", wraps=mix_message) as mix,
        mock.patch.object(family, "short_convolution", wraps=short_convolution) as convolution,
        mock.patch.object(family, "l2_clip", wraps=l2_clip) as clip,
        mock.patch.object(family, "sigmoid_gate", wraps=sigmoid_gate) as output_gate,
    ):
        loss = model(input_ids=input_ids, labels=input_ids).loss
        loss.backward()
    grads = {name: param.grad.detach().cpu().clone() for name, param in model.named_parameters()}
    calls = (residual, mix, convolution, clip, output_gate)
    return loss.item(), grads, tuple(entry.call_count for entry in calls)


def _tiny_checkpointed_model() -> torch.nn.Module:
    apply_inkling2_patches()
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"])
    excite_messages(model)
    model.train().gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    return model


def _assert_matches_the_eager_step(loss, grads, eager_loss, eager_grads) -> None:
    assert abs(loss - eager_loss) <= MODEL_LOSS_TOL * abs(eager_loss), (loss, eager_loss)
    assert grads.keys() == eager_grads.keys()
    errors = {name: fro_rel_err(grads[name], grad) for name, grad in eager_grads.items() if grad.norm() > 0}
    worst = max(errors, key=errors.get)
    assert errors[worst] < MODEL_GRAD_TOL, f"{worst}: {errors[worst]:.2e}"


def check_a_checkpointed_step_runs_on_warmed_kernels_and_matches_the_eager_model() -> None:
    model = _tiny_checkpointed_model()
    config = TINY_INKLING2_LOOP_TEXT
    looped = config["loop_layer_index_end"] - config["loop_layer_index_start"]
    later_passes = config["loop_num_passes"] - 1
    layer_calls = config["num_hidden_layers"] + looped * later_passes
    input_ids = torch.randint(0, config["vocab_size"], (1, 24), generator=torch.Generator().manual_seed(1))
    eager_loss, eager_grads, calls = _model_step(model, input_ids)
    assert calls == (0, 0, 0, 0, 0), "a CPU step ran the kernels"
    model.to(DEV)
    _clear_kernel_caches(_FAMILY_KERNEL_FUNCTIONS)
    warm_registered_kernels(model)
    warm = _compiled_binaries(_FAMILY_KERNEL_FUNCTIONS)
    assert warm > 0, "the registered warm-ups compiled nothing"
    loss, grads, (residual_calls, mix_calls, convolution_calls, clip_calls, gate_calls) = _model_step(model, input_ids)
    compiled = _compiled_binaries(_FAMILY_KERNEL_FUNCTIONS) - warm
    assert compiled == 0, f"the step compiled {compiled} binaries the model's warm-ups had not"
    # Two residuals a layer call less the first layer's attention input, each again in its layer's recompute, and the
    # final norm's; four gates a looped layer call of a later pass, each again in the recompute.
    assert residual_calls == 2 * (2 * layer_calls - 1) + 1, f"{residual_calls} residual calls ran the kernels"
    assert mix_calls == 2 * 4 * looped * later_passes, f"{mix_calls} gate calls ran the kernels"
    assert convolution_calls > 0, "no short convolution ran its kernel"
    # A layer call clips its queries, its keys and its relative states and gates its output, each again in the
    # recompute.
    assert clip_calls == 2 * 3 * layer_calls, f"{clip_calls} clip calls ran the kernels"
    assert gate_calls == 2 * layer_calls, f"{gate_calls} output gate calls ran the kernels"
    _assert_matches_the_eager_step(loss, grads, eager_loss, eager_grads)


def check_the_switch_runs_a_checkpointed_step_on_the_eager_forms() -> None:
    """``HALO_INKLING2_KERNELS=0``: a CUDA step registers no warm-up, launches and compiles none of the family's
    kernels, and matches the CPU step."""
    model = _tiny_checkpointed_model()
    vocabulary = TINY_INKLING2_LOOP_TEXT["vocab_size"]
    input_ids = torch.randint(0, vocabulary, (1, 24), generator=torch.Generator().manual_seed(1))
    eager_loss, eager_grads, _ = _model_step(model, input_ids)
    model.to(DEV)
    _clear_kernel_caches(_FAMILY_KERNEL_FUNCTIONS)
    with mock.patch.object(family, "_KERNELS_ENABLED", False), mock.patch.object(kernel_warmups, "_warmups", []):
        apply_inkling2_patches()
        assert kernel_warmups._warmups == [], "the switch left a warm-up registered"
        warm_registered_kernels(model)
        loss, grads, calls = _model_step(model, input_ids)
    assert not any(calls), f"{calls} kernel calls ran with the switch off"
    compiled = _compiled_binaries(_FAMILY_KERNEL_FUNCTIONS)
    assert compiled == 0, f"{compiled} binaries compiled with the switch off"
    _assert_matches_the_eager_step(loss, grads, eager_loss, eager_grads)


@gpu_test_main(exact_world_size=1, prefix="message_gate_kernels", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for dtypes in DTYPES:
        name = "_".join(str(dtype).split(".")[-1] for dtype in dtypes)
        record_check(
            checks,
            f"functions_match_fp64_{name}",
            lambda dtypes=dtypes: check_functions_match_fp64_no_worse_than_eager(*dtypes),
        )
        record_check(
            checks,
            f"gate_matches_fp64_{name}",
            lambda dtypes=dtypes: check_the_patched_gate_matches_its_fp64_copy(*dtypes),
        )
    record_check(checks, "repeat_bitwise", check_runs_repeat_bitwise)
    record_check(checks, "negative_controls", check_negative_controls_fail_the_comparison)
    record_check(checks, "no_compile_after_warm_up", check_no_compile_after_the_warm_up)
    record_check(
        checks, "checkpointed_step", check_a_checkpointed_step_runs_on_warmed_kernels_and_matches_the_eager_model
    )
    record_check(checks, "switch_off_step", check_the_switch_runs_a_checkpointed_step_on_the_eager_forms)
    return {"checks": checks}


if __name__ == "__main__":
    run()
