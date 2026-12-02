#!/usr/bin/env python
"""Inkling 2's softcapped SwiGLU as a fused combine: its eager form is transformers' module to the bit, the kernel's
closed-form gradient is that function's derivative, and the EP layers latch it at their model's two caps. The Triton
body is ``tests/gpu/kernels/test_fused_glu.py``'s."""

from types import SimpleNamespace

import pytest
import torch
from transformers.models.inkling2.modeling_inkling2 import Inkling2SoftcappedSwiGLU
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopSoftcappedSwiGLU

from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.kernels.fused_glu import GluCombine, softcapped_silu_mul_eager
from tests.common.ep_reference import ep_layers
from tests.common.parallelism import single_process_ep_config
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

# Neither the release's caps (4 and 25) nor each other, so a default or a swap shows.
GATE_CAP, UP_CAP = 3.0, 7.0


def _gate_up(dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """Wide enough that both caps bend a share of the values and leave the rest near linear."""
    generator = torch.Generator().manual_seed(0)
    return tuple((torch.randn(64, 96, generator=generator) * 6).to(dtype) for _ in range(2))


@pytest.mark.parametrize("module_class", [Inkling2SoftcappedSwiGLU, Inkling2LoopSoftcappedSwiGLU])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_the_eager_combine_is_the_module_to_the_bit(module_class, dtype):
    module = module_class(SimpleNamespace(mlp_gate_softcap=GATE_CAP, mlp_up_softcap=UP_CAP))
    combine = GluCombine.softcapped_silu(GATE_CAP, UP_CAP)
    assert combine.name == "softcapped_silu"
    outputs, gradients = [], []
    for function in (module, combine, lambda gate, up: combine.packed(torch.cat([gate, up], dim=-1))):
        gate, up = (half.clone().requires_grad_(True) for half in _gate_up(dtype))
        out = function(gate, up)
        out.float().sum().backward()
        outputs.append(out.detach())
        gradients.append((gate.grad, up.grad))
    assert outputs[0].dtype == dtype
    for out, (gate_grad, up_grad) in zip(outputs[1:], gradients[1:], strict=True):
        assert torch.equal(out, outputs[0])
        assert torch.equal(gate_grad, gradients[0][0]) and torch.equal(up_grad, gradients[0][1])


def test_each_cap_is_a_live_argument_on_its_own_half():
    gate, up = _gate_up(torch.float32)
    reference = softcapped_silu_mul_eager(gate, up, GATE_CAP, UP_CAP)
    assert not torch.equal(softcapped_silu_mul_eager(gate, up, UP_CAP, GATE_CAP), reference), "the caps swap freely"
    assert not torch.equal(softcapped_silu_mul_eager(gate, up, 2 * GATE_CAP, UP_CAP), reference)
    assert not torch.equal(softcapped_silu_mul_eager(gate, up, GATE_CAP, 2 * UP_CAP), reference)
    uncapped = gate * torch.sigmoid(gate) * up
    assert (reference.abs() <= GATE_CAP * UP_CAP).all() and (uncapped.abs() > GATE_CAP * UP_CAP).any()


def test_the_kernels_gradient_is_the_functions_derivative():
    """The backward kernel's closed form, in fp64, against autograd through the function written out."""
    gate, up = (half.double().requires_grad_(True) for half in _gate_up(torch.float32))
    dout = torch.randn(gate.shape, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    out = torch.tanh(gate / GATE_CAP) * GATE_CAP * torch.sigmoid(gate) * (torch.tanh(up / UP_CAP) * UP_CAP)
    out.backward(dout)
    with torch.no_grad():
        gate_tanh, up_tanh, sigmoid = torch.tanh(gate / GATE_CAP), torch.tanh(up / UP_CAP), torch.sigmoid(gate)
        capped_gate, capped_up = gate_tanh * GATE_CAP, up_tanh * UP_CAP
        gate_grad = (1.0 - gate_tanh * gate_tanh) * sigmoid + capped_gate * sigmoid * (1.0 - sigmoid)
        dgate = dout * capped_up * gate_grad
        dup = dout * capped_gate * sigmoid * (1.0 - up_tanh * up_tanh)
    torch.testing.assert_close(dgate, gate.grad, rtol=1e-12, atol=1e-14)
    torch.testing.assert_close(dup, up.grad, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("family", ["inkling2_text", "inkling2_loop_text"])
def test_the_expert_layers_latch_the_combine_at_their_models_caps(family):
    torch.manual_seed(0)
    overrides = {"mlp_gate_softcap": GATE_CAP, "mlp_up_softcap": UP_CAP}
    model = apply_ep_layers(
        tiny_family_model(TINY_MOE_FAMILIES[family], overrides=overrides), single_process_ep_config()
    )
    layers = list(ep_layers(model))
    assert layers, "no expert layer was wrapped"
    gate_up = torch.cat(_gate_up(torch.bfloat16), dim=-1)
    for layer in layers:
        assert layer._fused_glu_mul == GluCombine.softcapped_silu(GATE_CAP, UP_CAP)
        assert torch.equal(layer._glu_combine_packed(gate_up), layer.act_fn(*gate_up.chunk(2, dim=-1)))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
