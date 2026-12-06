"""Inkling 2's patched forwards, on its classes and on Inkling-2-Mini's copies of them: the router and Mini's message
gates at the run dtype, the compact relative logits ``inkling2_relative_flex`` reads, short convolutions whose taps
stop at the start of each packed document, the block attention residual, the short convolution, the L2 clips, the
attention's output gate and Mini's message gates on their kernels, and the message read as plain matmuls."""

from __future__ import annotations

import functools
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling

from halo.env import env_flag
from halo.kernels.attention_residual import attention_residual, warm_attention_residual_kernels
from halo.kernels.l2_clip import l2_clip, warm_l2_clip_kernels
from halo.kernels.message_gate import message_gate_inputs, mix_message, warm_message_gate_kernels
from halo.kernels.short_convolution import short_convolution, warm_short_convolution_kernels
from halo.kernels.sigmoid_gate import sigmoid_gate, warm_sigmoid_gate_kernels
from halo.models.attention.inkling2_relative_flex import INKLING2_RELATIVE_FLEX
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.introspection.module_tree import embedding_module
from halo.models.introspection.param_roles import FP32_INTERLAYER_RESIDUAL_ATTR
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.segment_markers import positions_restart
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters

# ``Inkling2TopKRouter``'s renormalization floor.
_TOPK_WEIGHT_NORM_EPS = 1e-20
# ``HALO_INKLING2_KERNELS=0`` keeps the block attention residual, the short convolution, the L2 clips, the output gate
# and Mini's message gate on their eager forms on CUDA too, for a GPU where one of their kernels fails to build.
_KERNELS_ENABLED = env_flag("HALO_INKLING2_KERNELS", True)
# Kept for the parity tests: this module is the only one that replaces them.
UPSTREAM_GET_RELATIVE_DISTANCE = inkling2_modeling.get_relative_distance
UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD = inkling2_modeling.Inkling2BlockAttentionResidual.forward
UPSTREAM_LOOP_GET_RELATIVE_DISTANCE = inkling2_loop_modeling.get_relative_distance
UPSTREAM_MESSAGE_ATTENTION_RESIDUAL_FORWARD = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual.forward

# Set on the forward's ``position_ids``: per kernel size, the convolution taps that cross a document start, and
# whether a row restarts.
_CROSSING_TAPS_ATTR = "_inkling2_crossing_taps"
_RESTARTS_ATTR = "_inkling2_restarts"
# Set on Mini's message read while a pass runs its looped layers: the pass's two inputs and their normalized stack.
_MESSAGE_STATES_ATTR = "_inkling2_message_states"


def _router_forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The upstream router matmuls fp32 hidden states against a weight transformers pins to fp32; the toolkit trains
    that weight at the run dtype (FSDP2 takes one dtype per shard group), so it is upcast at use."""
    flat = hidden_states.float().reshape(-1, self.hidden_dim)
    logits = F.linear(flat, self.weight.float())
    scores = self.score_fn(logits)
    indices = torch.topk(scores + self.e_score_correction_bias, self.top_k, dim=-1, sorted=False).indices
    weights = scores.gather(1, indices)
    weights = weights / (weights.sum(dim=-1, keepdim=True) + _TOPK_WEIGHT_NORM_EPS)
    return logits, weights * self.routed_scaling_factor, indices


def _uses_kernels(states: torch.Tensor) -> bool:
    """Whether a call runs on the family's kernels, which compute in fp32: on CUDA unless ``HALO_INKLING2_KERNELS``
    is off, and outside autocast, under which the eager forms' matmuls and sums take the autocast dtype."""
    return _KERNELS_ENABLED and states.is_cuda and not torch.is_autocast_enabled(states.device.type)


def _block_attention_residual_forward(self, block_states, partial_block_states):
    """Each position's queries attend over its block states, normalized, with a softmax over the blocks. On CUDA one
    kernel per direction reads the finished blocks and the partial one where they lie (:func:`attention_residual`).
    Off CUDA, under autocast and before the first block is finished, it is two matmuls over their fp32 stack, the
    eager attention upstream's attention interface runs for this family."""
    hidden_size = partial_block_states.shape[-1]
    queries = self.query.view(-1, hidden_size)
    if _uses_kernels(partial_block_states) and block_states.shape[-2]:
        mixed = attention_residual(block_states, partial_block_states, queries, self.norm.eps)
        # One query's gradient returns through a view, where unbind would stack it into a copy.
        return (mixed.squeeze(-2),) if mixed.shape[-2] == 1 else mixed.unbind(-2)
    stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
    stacked_states = self.norm(stacked_states)
    # [..., blocks, queries], normalized over the blocks
    weights = (stacked_states @ queries.float().T * hidden_size**-0.5).softmax(dim=-2)
    return (weights.transpose(-1, -2) @ stacked_states).unbind(-2)


def _state_dtype(model: nn.Module) -> torch.dtype | None:
    """The dtype a decoder's states arrive in, its input embedding's; None for a model that names no embedding."""
    embedding = embedding_module(model, "input")
    return None if embedding is None else embedding.weight.dtype


def _both_families(*names: str) -> tuple[type, ...]:
    """Inkling 2's and Inkling-2-Mini's copies of the named classes."""
    modules = ((inkling2_modeling, "Inkling2"), (inkling2_loop_modeling, "Inkling2Loop"))
    return tuple(getattr(modeling, f"{prefix}{name}") for modeling, prefix in modules for name in names)


def _warm_cuda_layouts(layouts: set[tuple], warm_kernels) -> None:
    """``warm_kernels`` on each layout of a CUDA device, the device first in a layout."""
    for device, *layout in sorted(layouts, key=str):
        if device.type == "cuda":
            warm_kernels(device, *layout)


def attention_residual_layouts(model: nn.Module) -> set[tuple]:
    """``(device, state dtype, query dtype, most finished blocks, queries, hidden size, norm eps)`` of each block
    attention residual of ``model``."""
    classes = _both_families("BlockAttentionResidual")
    residuals = [module for module in model.modules() if isinstance(module, classes)]
    # Read only for a model holding a residual: another family's model may name no input embedding.
    state_dtype = _state_dtype(model) if residuals else None
    if state_dtype is None:
        return set()
    return {
        (
            module.query.device,
            state_dtype,
            module.query.dtype,
            math.ceil(module.config.num_hidden_layers / module.config.n_layers_per_attn_res_block),
            module.query.numel() // module.query.shape[-1],
            module.query.shape[-1],
            module.norm.eps,
        )
        for module in residuals
    }


def warm_attention_residuals(model: nn.Module) -> None:
    """Compile the kernels each CUDA block attention residual of ``model`` runs, so no step compiles one. Rank-local,
    no collective."""
    _warm_cuda_layouts(attention_residual_layouts(model), warm_attention_residual_kernels)


def _gate_projection(linear: nn.Module, inputs: torch.Tensor) -> torch.Tensor:
    """``linear`` through its own call, which FSDP2's unshard hooks and a PEFT adapter wrap, on input at its weight's
    dtype: fp32 where the run keeps the pin (fp32 masters), the run dtype where it casts it, which upstream's fp32
    input would not meet."""
    return linear(inputs.to(linear.weight.dtype)).float()


def _message_gate_forward(self, hidden_states: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
    """Inkling-2-Mini's ``(1 - forget) * hidden + gain * message``, each gate the tanh of a projection of the
    normalized hidden state and message. On CUDA the projections' input and the mix each run as one kernel per
    direction (:func:`message_gate_inputs`, :func:`mix_message`); off CUDA and under autocast, the eager form.
    Upstream runs the two gate projections on fp32 inputs against the weights it pins to fp32, which the run dtype
    casts."""
    if _uses_kernels(hidden_states):
        # A layer hands slices of its stacked messages; one copy serves both kernels and their backwards.
        hidden_states, message = hidden_states.contiguous(), message.contiguous()
        gates = message_gate_inputs(hidden_states, message, self.norm.eps, self.down_proj.weight.dtype)
        # fp32 between the projections, as the eager form: the two gates' gradients add there and round once.
        gates = self.down_proj(gates).float()
        forget = self.forget_gate_proj(gates.to(self.forget_gate_proj.weight.dtype))
        gain = self.message_gate_proj(gates.to(self.message_gate_proj.weight.dtype))
        return mix_message(forget, gain, hidden_states, message)
    hidden_states, message = hidden_states.float(), message.float()
    gate_hidden_states = torch.cat([self.norm(hidden_states), self.norm(message)], dim=-1)
    gate_hidden_states = self.down_proj(gate_hidden_states.to(self.down_proj.weight.dtype)).float()
    forget_gate = torch.tanh(_gate_projection(self.forget_gate_proj, gate_hidden_states))
    message_gate = torch.tanh(_gate_projection(self.message_gate_proj, gate_hidden_states))
    return (1 - forget_gate) * hidden_states + message_gate * message


def message_gate_layouts(model: nn.Module) -> set[tuple]:
    """``(device, input dtype, gate dtype, hidden size, norm eps)`` of each message gate of ``model``."""
    return {
        (
            module.down_proj.weight.device,
            module.down_proj.weight.dtype,
            module.forget_gate_proj.weight.dtype,
            module.forget_gate_proj.weight.shape[0],
            module.norm.eps,
        )
        for module in model.modules()
        if isinstance(module, inkling2_loop_modeling.Inkling2LoopMessageGate)
    }


def short_convolution_layouts(model: nn.Module) -> set[tuple]:
    """``(device, state dtype, weight dtype, channels, taps)`` of each static short convolution of ``model``."""
    classes = _both_families("ShortConvolution")
    convolutions = [module for module in model.modules() if isinstance(module, classes)]
    state_dtype = _state_dtype(model) if convolutions else None
    if state_dtype is None:
        return set()
    return {
        (
            module.conv1d.weight.device,
            state_dtype,
            module.conv1d.weight.dtype,
            module.conv1d.weight.shape[0],
            module.conv_kernel_size,
        )
        for module in convolutions
    }


def warm_short_convolutions(model: nn.Module) -> None:
    """Compile the kernels each CUDA short convolution of ``model`` runs, so no step compiles one. Rank-local, no
    collective."""
    _warm_cuda_layouts(short_convolution_layouts(model), warm_short_convolution_kernels)


def _l2_clip_forward(upstream, scaled: bool, log_scaled: bool):
    """An L2 clip as one kernel per direction on CUDA (:func:`l2_clip`), under the learned scale and ahead of the log
    scale of the classes that hold them; off CUDA and under autocast, upstream's eager form."""

    @functools.wraps(upstream)
    def forward(self, hidden_states, *position_ids):
        if not _uses_kernels(hidden_states):
            return upstream(self, hidden_states, *position_ids)
        threshold = self.l2_clip.threshold if log_scaled else self.threshold
        clipped = l2_clip(hidden_states, self.scale if scaled else None, threshold)
        return self.log_scale(clipped, *position_ids) if log_scaled else clipped

    return forward


def _gated_output_projection_forward(upstream):
    """The attention output times the sigmoid of its gate as one kernel per direction on CUDA
    (:func:`sigmoid_gate`), between the module's two projections; off CUDA and under autocast, upstream's eager
    form."""

    @functools.wraps(upstream)
    def forward(self, attn_output, hidden_states):
        if not _uses_kernels(attn_output):
            return upstream(self, attn_output, hidden_states)
        return self.linear(sigmoid_gate(attn_output, self.gate_proj(hidden_states)))

    return forward


def l2_clip_layouts(model: nn.Module) -> set[tuple]:
    """``(device, state dtype, scale dtype, heads, width)`` of each L2 clip of ``model``, the scale dtype None for a
    key projection's, which has no scale."""
    scaled_classes = _both_families("ScaledL2Clip", "LogScaledL2Clip")
    projections, clips = _both_families("KeyValueProjection"), _both_families("L2Clip")
    scaled = [module for module in model.modules() if isinstance(module, scaled_classes)]
    keys = [module for module in model.modules() if isinstance(module, projections) and isinstance(module.norm, clips)]
    state_dtype = _state_dtype(model) if scaled or keys else None
    if state_dtype is None:
        return set()
    layouts = {(module.scale.device, state_dtype, module.scale.dtype, *module.scale.shape) for module in scaled}
    for module in keys:
        weight = module.linear.weight
        layouts.add((weight.device, state_dtype, None, weight.shape[0] // module.head_dim, module.head_dim))
    return layouts


def sigmoid_gate_layouts(model: nn.Module) -> set[tuple]:
    """``(device, state dtype, gate dtype)`` of each gated output projection of ``model``."""
    classes = _both_families("GatedOutputProjection")
    gates = [module.gate_proj.weight for module in model.modules() if isinstance(module, classes)]
    state_dtype = _state_dtype(model) if gates else None
    if state_dtype is None:
        return set()
    return {(weight.device, state_dtype, weight.dtype) for weight in gates}


def warm_l2_clips(model: nn.Module) -> None:
    """Compile the kernels each CUDA L2 clip of ``model`` runs, so no step compiles one. Rank-local, no collective."""
    _warm_cuda_layouts(l2_clip_layouts(model), warm_l2_clip_kernels)


def warm_sigmoid_gates(model: nn.Module) -> None:
    """Compile the kernels each CUDA gated output projection of ``model`` runs, so no step compiles one. Rank-local,
    no collective."""
    _warm_cuda_layouts(sigmoid_gate_layouts(model), warm_sigmoid_gate_kernels)


def warm_message_gates(model: nn.Module) -> None:
    """Compile the kernels each CUDA message gate of ``model`` runs, so no step compiles one. Rank-local, no
    collective."""
    _warm_cuda_layouts(message_gate_layouts(model), warm_message_gate_kernels)


def _previous_pass_states(self, block_states, partial_block_states, loop_layer_idx) -> torch.Tensor:
    """The previous pass's block states, stacked and normalized. A pass hands every looped layer the same two tensors,
    so the stack is built at the first of them and dropped at the last, where upstream builds one per layer and the
    graph keeps each to the backward."""
    held = getattr(self, _MESSAGE_STATES_ATTR, None)
    if held is None or held[0] is not block_states or held[1] is not partial_block_states:
        stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
        held = (block_states, partial_block_states, self.norm(stacked_states))
    setattr(self, _MESSAGE_STATES_ATTR, None if loop_layer_idx == self.query.shape[0] - 1 else held)
    return held[2]


def _message_attention_residual_forward(self, block_states, partial_block_states, loop_layer_idx):
    """Inkling-2-Mini's messages: a looped layer's four queries (query, key, value, MLP) attend over the previous
    pass's block states, as :func:`_block_attention_residual_forward`. Upstream hands them to the attention interface,
    which under ``inkling2_relative_flex`` would run the toolkit kernel on a call that has no heads."""
    stacked_states = _previous_pass_states(self, block_states, partial_block_states, loop_layer_idx)
    hidden_size = stacked_states.shape[-1]
    queries = self.query[loop_layer_idx].float()
    # [..., blocks, 4], normalized over the blocks -> [..., 4, hidden]
    weights = (stacked_states @ queries.T * hidden_size**-0.5).softmax(dim=-2)
    return weights.transpose(-1, -2) @ stacked_states


def _relative_distance_forward(upstream):
    """Without a cache, every layer's distance is ``arange(q)[:, None] - arange(q)[None, :]``, which the model builds
    as two dense int64 ``[q_len, q_len]`` matrices held through the decoder loop (16 GiB at 32,768 tokens) while
    ``inkling2_relative_flex`` reads only their shape. Here it is a zero-stride view of that shape, and the eager bias
    rebuilds the values for its own layer."""

    @functools.wraps(upstream)
    def get_relative_distance(inputs_embeds, cache, is_sliding):
        if cache is not None:
            return upstream(inputs_embeds, cache, is_sliding)
        q_len = inputs_embeds.shape[1]
        return torch.zeros((), dtype=torch.long, device=inputs_embeds.device).expand(q_len, q_len)

    return get_relative_distance


def _relative_position_bias_forward(upstream):
    """Under ``inkling2_relative_flex``, the ``[batch, heads, q_len, rel_extent]`` logits in place of the dense
    ``[batch, heads, q_len, kv_len]`` bias the eager path adds."""

    def forward(self, hidden_states, relative_distance, position_ids):
        # A KV-cache decode step has fewer queries than keys and runs the eager attention.
        q_len, kv_len = relative_distance.shape[-2:]
        if not getattr(self, "emits_compact_logits", False) or q_len != kv_len:
            if relative_distance.stride() == (0, 0):  # get_relative_distance's stand-in for an uncached forward
                positions = torch.arange(q_len, device=relative_distance.device)
                relative_distance = positions[:, None] - positions[None, :]
            return upstream(self, hidden_states, relative_distance, position_ids)
        relative_states = self.linear(hidden_states).view(*hidden_states.shape[:-1], self.num_heads, -1)
        relative_states = self.norm(relative_states, position_ids)
        # relative_states: [batch, q_len, num_heads, d_rel] -> [batch, num_heads, q_len, rel_extent]
        return (relative_states @ self.proj).transpose(1, 2)

    return forward


def _decoder_layer_forward(upstream):
    """Sets what the layer's patched modules read for this call: whether the relative logits stay compact, and on each
    short convolution the ``position_ids`` of a full-sequence forward (None under a KV cache). Set per layer call, so
    a gradient-checkpoint recompute, which calls the layer again, sets it too, as does each pass of a looped layer."""

    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(self, *args, **kwargs):
        attention = self.self_attn
        attention.relative_position_bias.emits_compact_logits = (
            attention.config._attn_implementation == INKLING2_RELATIVE_FLEX
        )
        positions = kwargs.get("position_ids") if kwargs.get("cache") is None else None
        convolutions = (
            attention.k_proj.sconv,
            attention.v_proj.sconv,
            self.post_attention_convolution,
            self.post_mlp_convolution,
        )
        for convolution in convolutions:
            convolution.document_positions = positions
        try:
            return upstream(self, *args, **kwargs)
        finally:
            for convolution in convolutions:
                convolution.document_positions = None

    return forward


def crossing_taps(position_ids: torch.Tensor, kernel_size: int) -> tuple[tuple[int, torch.Tensor], ...]:
    """Per lag, the tokens of a one-row ``position_ids`` whose tap at that lag reaches into the previous document:
    ``position < lag <= token index``. Empty on a row holding one document."""
    cache = getattr(position_ids, _CROSSING_TAPS_ATTR, None)
    if cache is None:
        cache = {}
        setattr(position_ids, _CROSSING_TAPS_ATTR, cache)
    if kernel_size not in cache:
        positions = position_ids[0]
        index = torch.arange(positions.shape[0], device=positions.device)
        taps = []
        for lag in range(1, kernel_size):
            tokens = torch.nonzero((positions < lag) & (index >= lag)).squeeze(-1)
            if tokens.numel():
                taps.append((lag, tokens))
        cache[kernel_size] = tuple(taps)
    return cache[kernel_size]


def _has_restart(position_ids: torch.Tensor) -> bool:
    restarts = getattr(position_ids, _RESTARTS_ATTR, None)
    if restarts is None:
        restarts = positions_restart(position_ids)
        setattr(position_ids, _RESTARTS_ATTR, restarts)
    return restarts


def _layer_crossing_taps(convolution, hidden_states: torch.Tensor) -> tuple[tuple[int, torch.Tensor], ...]:
    positions = getattr(convolution, "document_positions", None)
    if positions is None or positions.dim() != 2:
        return ()
    if positions.shape[0] != 1:
        if _has_restart(positions):
            raise ValueError(
                f"position_ids of shape {tuple(positions.shape)} restart inside a row: the short convolutions stop "
                "their taps at document starts on one [1, N] row only; packed documents run as one [1, N] row."
            )
        return ()
    taps = crossing_taps(positions, convolution.conv_kernel_size)
    if taps and hidden_states.shape[0] != 1:
        raise ValueError(
            f"A batch of {hidden_states.shape[0]} rows shares one position_ids row that restarts; packed documents "
            "run as one [1, N] row."
        )
    return taps


def _short_convolution_forward(upstream):
    """On a packed row, the upstream convolution less the taps that reach into the previous document. A full-sequence
    row holding one document runs the convolution, its residual and its scale as one kernel per direction on CUDA
    (:func:`short_convolution`), and the upstream forward off CUDA, under autocast, under a cache or with what the
    kernel does not read (a bias, ``seq_idx``)."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input=None, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
        if not taps:
            fusable = cache is None and self.conv1d.bias is None and kwargs.get("seq_idx") is None
            if fusable and _uses_kernels(hidden_states):
                return short_convolution(hidden_states, self.conv1d.weight.squeeze(1), conv_mask)
            return upstream(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        input_dtype = hidden_states.dtype
        residual = hidden_states.float()
        context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
        weight = self.conv1d.weight.squeeze(1)
        out = inkling2_modeling.causal_conv1d_fn(context, weight, self.conv1d.bias)
        # Output t sums weight[:, K - 1 - lag] * x[t - lag]; remove the terms whose source token is another document's.
        for lag, tokens in taps:
            leaked = weight[:, self.conv_kernel_size - 1 - lag, None] * context[0][:, tokens - lag]
            out = out.index_add(-1, tokens, -leaked.to(out.dtype).unsqueeze(0))
        out = (out.transpose(1, 2) + residual) / math.sqrt(self.conv_kernel_size + 1)
        return out.to(input_dtype)

    return forward


def _dynamic_short_convolution_forward(upstream):
    """On a packed row, the upstream convolution with each tap's weight zeroed where it reaches into the previous
    document; a row holding one document runs the upstream forward."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
        if not taps:
            return upstream(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        kernel_size = self.conv_kernel_size
        input_dtype = hidden_states.dtype
        batch_size, seq_len, hidden_size = hidden_states.shape
        dynamic_weights = self.weight_proj(dynamic_input).float()
        dynamic_weights = dynamic_weights.view(batch_size, seq_len, self.num_heads, 1, kernel_size)
        weights = self.static_weight.float().T.view(self.num_heads, -1, kernel_size) + dynamic_weights
        # The tap at lag l reads the token l back, which is in this token's document only while l <= its position.
        positions = self.document_positions[0]
        reach = positions[:, None] >= torch.arange(kernel_size, device=positions.device)
        weights = weights * reach[None, :, None, None, :]

        residual = hidden_states.float()
        context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
        context = F.pad(context, (kernel_size - 1, 0))
        windows = context.unfold(-1, kernel_size, 1).flip(-1).transpose(1, 2)
        windows = windows.reshape(batch_size, seq_len, self.num_heads, -1, kernel_size)
        out = (windows * weights).sum(-1).reshape(batch_size, seq_len, hidden_size)
        return ((out + residual) / math.sqrt(2 * kernel_size + 1)).to(input_dtype)

    return forward


_CONVOLUTION_PARAMETERS = ("self", "hidden_states", "dynamic_input", "cache", "conv_mask", "cache_offset", "kwargs")


def _patch_module(modeling, prefix: str, decoder_layers: tuple[str, ...]) -> None:
    """One modeling module's copies of the Inkling 2 classes, ``prefix`` naming them (``Inkling2``, ``Inkling2Loop``)."""

    def cls(name: str):
        return getattr(modeling, f"{prefix}{name}")

    router = cls("TopKRouter")
    if router.forward is _router_forward:
        return
    upstream = {
        "relative_distance": modeling.get_relative_distance,
        "relative_position_bias": cls("RelativePositionBias").forward,
        "short_convolution": cls("ShortConvolution").forward,
        "dynamic_short_convolution": cls("DynamicShortConvolution").forward,
        "gated_output_projection": cls("GatedOutputProjection").forward,
    }
    clips = (("L2Clip", False, False), ("ScaledL2Clip", True, False), ("LogScaledL2Clip", True, True))
    verify_upstream_parameters(router.forward, ("self", "hidden_states"), "_router_forward")
    verify_upstream_parameters(
        upstream["relative_distance"], ("inputs_embeds", "cache", "is_sliding"), "_relative_distance_forward"
    )
    verify_upstream_parameters(
        upstream["relative_position_bias"],
        ("self", "hidden_states", "relative_distance", "position_ids"),
        "_relative_position_bias_forward",
    )
    verify_upstream_parameters(upstream["short_convolution"], _CONVOLUTION_PARAMETERS, "_short_convolution_forward")
    verify_upstream_parameters(
        upstream["dynamic_short_convolution"], _CONVOLUTION_PARAMETERS, "_dynamic_short_convolution_forward"
    )
    verify_upstream_parameters(
        cls("BlockAttentionResidual").forward,
        ("self", "block_states", "partial_block_states"),
        "_block_attention_residual_forward",
    )
    verify_upstream_parameters(
        upstream["gated_output_projection"],
        ("self", "attn_output", "hidden_states"),
        "_gated_output_projection_forward",
    )
    for name, scaled, _ in clips:
        parameters = ("self", "hidden_states", "position_ids") if scaled else ("self", "hidden_states")
        verify_upstream_parameters(cls(name).forward, parameters, "_l2_clip_forward")
    patch_layer_forward(router, _router_forward)
    modeling.get_relative_distance = _relative_distance_forward(upstream["relative_distance"])
    patch_layer_forward(cls("BlockAttentionResidual"), _block_attention_residual_forward)
    patch_layer_forward(
        cls("RelativePositionBias"), _relative_position_bias_forward(upstream["relative_position_bias"])
    )
    patch_layer_forward(cls("ShortConvolution"), _short_convolution_forward(upstream["short_convolution"]))
    patch_layer_forward(
        cls("DynamicShortConvolution"), _dynamic_short_convolution_forward(upstream["dynamic_short_convolution"])
    )
    patch_layer_forward(
        cls("GatedOutputProjection"), _gated_output_projection_forward(upstream["gated_output_projection"])
    )
    for name, scaled, log_scaled in clips:
        patch_layer_forward(cls(name), _l2_clip_forward(cls(name).forward, scaled, log_scaled))
    for name in decoder_layers:
        layer = cls(name)
        patch_layer_forward(layer, _decoder_layer_forward(layer.forward))


def apply_inkling2_patches() -> None:
    """Inkling 2's and Inkling-2-Mini's modules, each patched once."""
    _patch_module(inkling2_modeling, "Inkling2", ("SlidingDecoderLayer", "FullDecoderLayer"))
    message_residual = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual
    message_gate = inkling2_loop_modeling.Inkling2LoopMessageGate
    if message_residual.forward is not _message_attention_residual_forward:
        verify_upstream_parameters(
            message_residual.forward,
            ("self", "block_states", "partial_block_states", "loop_layer_idx"),
            "_message_attention_residual_forward",
        )
        verify_upstream_parameters(message_gate.forward, ("self", "hidden_states", "message"), "_message_gate_forward")
    _patch_module(
        inkling2_loop_modeling,
        "Inkling2Loop",
        ("SlidingDecoderLayer", "FullDecoderLayer", "SlidingLoopDecoderLayer", "FullLoopDecoderLayer"),
    )
    if message_residual.forward is not _message_attention_residual_forward:
        patch_layer_forward(message_residual, _message_attention_residual_forward)
        patch_layer_forward(message_gate, _message_gate_forward)
    if _KERNELS_ENABLED:
        register_kernel_warmup(warm_attention_residuals)
        register_kernel_warmup(warm_message_gates)
        register_kernel_warmup(warm_short_convolutions)
        register_kernel_warmup(warm_l2_clips)
        register_kernel_warmup(warm_sigmoid_gates)
    # A later pass hands each looped layer its messages as an fp32 positional input, which one process keeps fp32. The
    # FSDP2 wrap's forward-input cast would round them to the run dtype at every looped layer, so it is left off.
    for name in ("SlidingLoopDecoderLayer", "FullLoopDecoderLayer"):
        setattr(getattr(inkling2_loop_modeling, f"Inkling2Loop{name}"), FP32_INTERLAYER_RESIDUAL_ATTR, True)
