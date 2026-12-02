"""Inkling 2's block attention residual patch: off CUDA, upstream's residual's outputs and input gradients under the
eager attention, from one block state to the full stack and for one and three queries, as plain matmuls;
``apply_inkling2_patches`` installs it and registers the warm-up of the kernels it runs on CUDA, which
``tests/gpu/kernels/test_attention_residual_kernels.py`` holds to the same residual."""

from types import SimpleNamespace

import pytest
import torch
from transformers.models.inkling2.modeling_inkling2 import Inkling2BlockAttentionResidual

from halo.models import kernel_warmups
from halo.models.families import inkling2
from halo.models.families.inkling2 import (
    UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD,
    _block_attention_residual_forward,
    apply_inkling2_patches,
    attention_residual_layouts,
    warm_attention_residuals,
    warm_message_gates,
)

CUDA = torch.device("cuda", 0)
HIDDEN = 64
LAYERS, LAYERS_PER_BLOCK = 48, 6
# Inkling-2-Small's 48 layers in blocks of 6: the final residual reads all eight finished blocks.
BLOCK_COUNTS = (0, 1, 8)


def _scored(forward, module, block_states, partial):
    block_states.grad = partial.grad = None
    outputs = torch.stack(forward(module, block_states, partial))
    weights = torch.linspace(-1.0, 1.0, HIDDEN)
    (outputs * weights).sum().backward()
    return outputs.detach(), block_states.grad.clone(), partial.grad.clone()


@pytest.mark.parametrize("num_queries", [1, 3])
@pytest.mark.parametrize("blocks", BLOCK_COUNTS)
def test_the_patch_is_the_upstream_residual(num_queries, blocks):
    torch.manual_seed(0)
    config = SimpleNamespace(hidden_size=HIDDEN, _attn_implementation="eager")
    module = Inkling2BlockAttentionResidual(config, num_queries=num_queries)
    torch.nn.init.normal_(module.query, std=1.0)
    block_states = torch.randn(2, 7, blocks, HIDDEN, requires_grad=True)
    partial = torch.randn(2, 7, HIDDEN, requires_grad=True)
    expected = _scored(UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD, module, block_states, partial)
    actual = _scored(_block_attention_residual_forward, module, block_states, partial)
    assert actual[0].shape == (num_queries, 2, 7, HIDDEN)
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-6)


def test_apply_installs_the_residual_patch_and_registers_the_warm_ups_once(monkeypatch):
    monkeypatch.setattr(kernel_warmups, "_warmups", [])
    apply_inkling2_patches()
    apply_inkling2_patches()
    assert Inkling2BlockAttentionResidual.forward is _block_attention_residual_forward
    assert kernel_warmups._warmups == [warm_attention_residuals, warm_message_gates]


class _Decoder(torch.nn.Module):
    """A sliding layer's one-query residual and a full layer's three-query one, behind a bf16 input embedding."""

    def __init__(self):
        super().__init__()
        config = SimpleNamespace(
            hidden_size=HIDDEN,
            _attn_implementation="eager",
            num_hidden_layers=LAYERS,
            n_layers_per_attn_res_block=LAYERS_PER_BLOCK,
        )
        self.embed = torch.nn.Embedding(8, HIDDEN, dtype=torch.bfloat16)
        self.residuals = torch.nn.ModuleList(
            Inkling2BlockAttentionResidual(config, num_queries=queries) for queries in (1, 3, 1)
        )

    def get_input_embeddings(self):
        return self.embed


def test_the_layouts_are_read_off_the_models_modules():
    cpu = torch.device("cpu")
    assert attention_residual_layouts(_Decoder()) == {
        (cpu, torch.bfloat16, torch.float32, LAYERS // LAYERS_PER_BLOCK, queries, HIDDEN, 1e-6) for queries in (1, 3)
    }
    assert attention_residual_layouts(torch.nn.Linear(2, 2)) == set()


def test_the_warm_up_compiles_each_cuda_layout_once_and_none_off_cuda(monkeypatch):
    calls = []
    monkeypatch.setattr(inkling2, "warm_attention_residual_kernels", lambda *arguments: calls.append(arguments))
    model = _Decoder()
    warm_attention_residuals(model)
    assert calls == [], "a CPU residual warmed a kernel"
    real = attention_residual_layouts
    monkeypatch.setattr(
        inkling2, "attention_residual_layouts", lambda model: {(CUDA, *layout[1:]) for layout in real(model)}
    )
    warm_attention_residuals(model)
    assert calls == [
        (CUDA, torch.bfloat16, torch.float32, LAYERS // LAYERS_PER_BLOCK, queries, HIDDEN, 1e-6) for queries in (1, 3)
    ]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
