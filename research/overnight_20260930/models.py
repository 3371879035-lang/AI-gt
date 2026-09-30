"""Small CPU structural models for the 2026-09-30 research run.

Contract: ``make_model(config, n_features)(x)`` predicts two standardized
targets (Iron, Time).  The caller owns scaling, folds, seeds, early stopping,
and the supervised objective.  ``auxiliary_loss()`` is reconstruction MSE
from the most recent forward and must be explicitly weighted by the caller.
Neither inference nor latent relaxation accepts labels.

PC steps are unrolled descent on input reconstruction, bottom-up anchoring,
and hierarchical agreement. Supervised task gradients train all steps;
reconstruction is only an optional small auxiliary term. ``forward_with_steps``
permits a same-weights zero-step comparison, independent of retraining.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _groups(config: Mapping[str, Any], n_features: int) -> list[list[int]]:
    requested = config.get("feature_groups")
    if requested is None:
        # An arbitrary deterministic computational partition, not a claim
        # that neighbouring columns constitute physical groups.
        count = min(4, n_features)
        groups = [list(range(i * n_features // count, (i + 1) * n_features // count))
                  for i in range(count)]
    else:
        if isinstance(requested, Mapping):
            requested = list(requested.values())
        groups = [list(map(int, group)) for group in requested]
    flat = [column for group in groups for column in group]
    if not groups or any(not group for group in groups):
        raise ValueError("feature_groups must contain non-empty groups")
    if sorted(flat) != list(range(n_features)):
        raise ValueError("feature_groups must partition all feature indices exactly once")
    return groups


def _head(n_inputs: int, hidden: int) -> nn.Module:
    if hidden == 0:
        return nn.Linear(n_inputs, 1)
    return nn.Sequential(nn.Linear(n_inputs, hidden), nn.SiLU(), nn.Linear(hidden, 1))


class StructuralModel(nn.Module):
    def __init__(self, config: Mapping[str, Any], n_features: int):
        super().__init__()
        if n_features <= 0:
            raise ValueError("n_features must be positive")
        self.config = dict(config)
        self.n_features = n_features
        self._last_auxiliary: Tensor | None = None

    def _check_input(self, x: Tensor) -> None:
        if x.ndim != 2 or x.shape[1] != self.n_features:
            raise ValueError(f"expected (N, {self.n_features}), received {tuple(x.shape)}")

    def auxiliary_loss(self) -> Tensor:
        if self._last_auxiliary is None:
            raise RuntimeError("call forward before auxiliary_loss")
        return self._last_auxiliary

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def zero_initialize_output(self) -> None:
        """Start a residual learner at exactly zero, with learnable outputs.

        The caller must use a zero target offset to make this equal the parent
        prediction. Only final task layers and raw skips are zeroed; no output
        clipping or post-fit shrinkage is introduced. Intermediate task heads,
        attention/PC bodies, and gates keep their original initialization.
        """
        task_layers: list[nn.Module] = []
        if hasattr(self, "linear"):
            task_layers.append(self.linear)
        if hasattr(self, "task_heads"):
            task_layers.extend(self.task_heads)
        if hasattr(self, "expert_task_heads"):
            task_layers.extend(head for heads in self.expert_task_heads for head in heads)
        if getattr(self, "raw_skip", None) is not None:
            task_layers.append(self.raw_skip)
        if not task_layers:
            raise RuntimeError("model has no registered task output layers")
        for task_head in task_layers:
            linear_layers = [layer for layer in task_head.modules() if isinstance(layer, nn.Linear)]
            if not linear_layers:
                raise RuntimeError("task output does not contain a Linear layer")
            output = linear_layers[-1]
            nn.init.zeros_(output.weight)
            if output.bias is not None:
                nn.init.zeros_(output.bias)


class LinearControl(StructuralModel):
    def __init__(self, config: Mapping[str, Any], n_features: int):
        super().__init__(config, n_features)
        self.linear = nn.Linear(n_features, 2)

    def forward(self, x: Tensor) -> Tensor:
        self._check_input(x)
        self._last_auxiliary = x.new_zeros(())
        return self.linear(x)


class _PCBase(StructuralModel):
    def __init__(self, config: Mapping[str, Any], n_features: int):
        super().__init__(config, n_features)
        self.steps = int(config.get("pc_steps", 3))
        self.step_size = float(config.get("pc_step_size", 0.15))
        self.anchor_weight = float(config.get("anchor_weight", 0.5))
        self.hierarchy_weight = float(config.get("hierarchy_weight", 0.25))
        self.stop_gradient = bool(config.get("pc_stop_gradient", False))
        if self.steps < 0 or self.step_size < 0:
            raise ValueError("pc_steps and pc_step_size must be non-negative")
        if self.anchor_weight < 0 or self.hierarchy_weight < 0:
            raise ValueError("PC energy weights must be non-negative")

    def _hierarchy_gradients(
        self, state: Tensor, initial: Tensor, upper: Tensor, upper_initial: Tensor,
        identities: Tensor, top_down: nn.Linear,
    ) -> tuple[Tensor, Tensor]:
        prediction = top_down(upper).unsqueeze(1) + identities.unsqueeze(0)
        error = state - prediction
        state_gradient = self.anchor_weight * (state - initial) + self.hierarchy_weight * error
        upper_gradient = (self.anchor_weight * (upper - upper_initial)
                          - self.hierarchy_weight * (error.mean(dim=1) @ top_down.weight))
        return state_gradient, upper_gradient

    def _update(self, state: Tensor, gradient: Tensor) -> Tensor:
        if self.stop_gradient:
            gradient = gradient.detach()
        # The exact same update is used during optimization and deployment.
        return state - self.step_size * gradient

    def forward(self, x: Tensor) -> Tensor:
        return self.forward_with_steps(x, self.steps)


class FieldAttentionPC(_PCBase):
    """Per-field tokens, task-specific pooling, and differentiable PC descent."""

    def __init__(self, config: Mapping[str, Any], n_features: int):
        super().__init__(config, n_features)
        dim = int(config.get("dim", 16))
        heads = int(config.get("heads", 2))
        depth = int(config.get("depth", 1))
        if dim <= 0 or heads <= 0 or dim % heads or depth <= 0:
            raise ValueError("positive dim must be divisible by heads and depth must be positive")
        self.dim = dim
        self.field_value = nn.Parameter(torch.randn(n_features, dim) * 0.15)
        self.field_identity = nn.Parameter(torch.randn(n_features, dim) * 0.05)
        layer = nn.TransformerEncoderLayer(
            dim, heads, dim_feedforward=2 * dim,
            dropout=float(config.get("dropout", 0.05)), activation="gelu",
            batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.input_norm = nn.LayerNorm(dim)
        self.decoder_weight = nn.Parameter(torch.randn(n_features, dim) / math.sqrt(dim))
        self.decoder_bias = nn.Parameter(torch.zeros(n_features))
        self.top_down = nn.Linear(dim, dim)
        self.task_queries = nn.Parameter(torch.randn(2, dim) / math.sqrt(dim))
        hidden = int(config.get("hidden", dim))
        self.task_heads = nn.ModuleList([_head(dim, hidden), _head(dim, hidden)])
        self.raw_skip = nn.Linear(n_features, 2, bias=False) if config.get("raw_skip", True) else None

    def forward_with_steps(self, x: Tensor, steps: int) -> Tensor:
        self._check_input(x)
        if steps < 0:
            raise ValueError("steps must be non-negative")
        tokens = x.unsqueeze(-1) * self.field_value + self.field_identity
        initial = self.encoder(self.input_norm(tokens))
        state = initial
        upper_initial = initial.mean(dim=1)
        upper = upper_initial
        for _ in range(steps):
            reconstruction = (state * self.decoder_weight).sum(dim=-1) + self.decoder_bias
            reconstruction_gradient = (reconstruction - x).unsqueeze(-1) * self.decoder_weight
            state_gradient, upper_gradient = self._hierarchy_gradients(
                state, initial, upper, upper_initial, self.field_identity, self.top_down)
            # Both updates use the same pre-update state (simultaneous descent).
            state, upper = (self._update(state, state_gradient + reconstruction_gradient),
                            self._update(upper, upper_gradient))
        reconstruction = (state * self.decoder_weight).sum(dim=-1) + self.decoder_bias
        self._last_auxiliary = F.mse_loss(reconstruction, x)
        scores = torch.einsum("bfd,td->btf", state, self.task_queries) / math.sqrt(self.dim)
        pools = torch.einsum("btf,bfd->btd", scores.softmax(dim=-1), state)
        prediction = torch.cat([head(pools[:, target]) for target, head in enumerate(self.task_heads)], dim=1)
        if self.raw_skip is not None:
            prediction = prediction + self.raw_skip(x)
        return prediction


class GroupPredictiveCoding(_PCBase):
    """Typed full-column group encoders with task-supervised latent inference."""

    def __init__(self, config: Mapping[str, Any], n_features: int):
        super().__init__(config, n_features)
        groups = _groups(config, n_features)
        dim = int(config.get("dim", 12))
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.dim = dim
        self.group_names = list(config["feature_groups"]) if isinstance(config.get("feature_groups"), Mapping) else None
        self.group_indices = []
        for number, group in enumerate(groups):
            name = f"group_index_{number}"
            self.register_buffer(name, torch.tensor(group, dtype=torch.long))
            self.group_indices.append(name)
        self.encoders = nn.ModuleList([
            nn.Sequential(nn.Linear(len(group), dim), nn.SiLU(), nn.Linear(dim, dim)) for group in groups
        ])
        self.decoders = nn.ModuleList([nn.Linear(dim, len(group)) for group in groups])
        self.group_identity = nn.Parameter(torch.randn(len(groups), dim) * 0.05)
        self.top_down = nn.Linear(dim, dim)
        hidden = int(config.get("hidden", dim))
        self.task_heads = nn.ModuleList([_head(len(groups) * dim, hidden), _head(len(groups) * dim, hidden)])
        self.raw_skip = nn.Linear(n_features, 2, bias=False) if config.get("raw_skip", True) else None
        self.group_attention = nn.Identity()
        if config.get('group_attention',False):
            layer=nn.TransformerEncoderLayer(dim,2,2*dim,dropout=.05,activation='gelu',batch_first=True,norm_first=True)
            self.group_attention=nn.TransformerEncoder(layer,1,enable_nested_tensor=False)

    def _decode_loss_and_gradient(self, state: Tensor, parts: list[Tensor]) -> tuple[Tensor, Tensor]:
        losses, gradients = [], []
        for number, (decoder, part) in enumerate(zip(self.decoders, parts)):
            error = decoder(state[:, number]) - part
            losses.append(error.square().mean())
            # Gradient of half mean squared reconstruction error for this group.
            gradients.append((error @ decoder.weight) / part.shape[1])
        return torch.stack(losses).mean(), torch.stack(gradients, dim=1)

    def forward_with_steps(self, x: Tensor, steps: int) -> Tensor:
        self._check_input(x)
        if steps < 0:
            raise ValueError("steps must be non-negative")
        parts = [x.index_select(1, getattr(self, name)) for name in self.group_indices]
        initial = torch.stack([encoder(part) for encoder, part in zip(self.encoders, parts)], dim=1)
        initial = initial + self.group_identity
        initial = self.group_attention(initial)
        state = initial
        upper_initial = initial.mean(dim=1)
        upper = upper_initial
        for _ in range(steps):
            _, reconstruction_gradient = self._decode_loss_and_gradient(state, parts)
            state_gradient, upper_gradient = self._hierarchy_gradients(
                state, initial, upper, upper_initial, self.group_identity, self.top_down)
            state, upper = (self._update(state, state_gradient + reconstruction_gradient),
                            self._update(upper, upper_gradient))
        self._last_auxiliary, _ = self._decode_loss_and_gradient(state, parts)
        flattened = state.flatten(1)
        prediction = torch.cat([head(flattened) for head in self.task_heads], dim=1)
        if self.raw_skip is not None:
            prediction = prediction + self.raw_skip(x)
        return prediction


class T2Interaction(StructuralModel):
    """Low-rank within/between-group products and smooth per-field bases.

    This is a structural residual learner, not the historical T2 checkpoint.
    Use matched, cross-fitted T2 residual targets externally when available.
    """

    def __init__(self, config: Mapping[str, Any], n_features: int):
        super().__init__(config, n_features)
        groups = _groups(config, n_features)
        rank = int(config.get("rank", 4))
        if rank <= 0:
            raise ValueError("rank must be positive")
        self.use_products = bool(config.get("use_products", True))
        self.use_smooth_basis = bool(config.get("use_smooth_basis", True))
        self.group_indices = []
        for number, group in enumerate(groups):
            name = f"group_index_{number}"
            self.register_buffer(name, torch.tensor(group, dtype=torch.long))
            self.group_indices.append(name)
        self.left = nn.ModuleList([nn.Linear(len(group), rank) for group in groups])
        self.right = nn.ModuleList([nn.Linear(len(group), rank) for group in groups])
        # Product dimensions remain identical when use_products=False, allowing
        # parameter- and initialization-matched mechanism controls.
        n_inputs = 2 * n_features + 2 * len(groups) * rank
        hidden = int(config.get("hidden", 16))
        self.task_heads = nn.ModuleList([_head(n_inputs, hidden), _head(n_inputs, hidden)])

    def forward(self, x: Tensor) -> Tensor:
        self._check_input(x)
        parts = [x.index_select(1, getattr(self, name)) for name in self.group_indices]
        left = torch.stack([layer(part) for layer, part in zip(self.left, parts)], dim=1)
        right = torch.stack([layer(part) for layer, part in zip(self.right, parts)], dim=1)
        if self.use_products:
            within = left * right
            across = left * right.roll(1, dims=1)
        else:
            within, across = left, right
        smooth = x * torch.tanh(x) if self.use_smooth_basis else torch.zeros_like(x)
        features = torch.cat([x, smooth, within.flatten(1), across.flatten(1)], dim=1)
        self._last_auxiliary = x.new_zeros(())
        return torch.cat([head(features) for head in self.task_heads], dim=1)


class ConditionalExperts(StructuralModel):
    """Continuous, task-trained mixtures without duration bins or classifiers.

    Every expert and both target-specific gates are learned only through the
    supervised target objective. ``gate_constant`` makes gating input-agnostic
    while retaining the identical parameters and initialization; it controls
    whether conditional routing helps over a learned global mixture.
    """

    def __init__(self, config: Mapping[str, Any], n_features: int):
        super().__init__(config, n_features)
        self.n_experts = int(config.get("experts", 3))
        hidden = int(config.get("expert_hidden", 12))
        gate_hidden = int(config.get("gate_hidden", 8))
        self.gate_constant = bool(config.get("gate_constant", False))
        self.temperature = float(config.get("gate_temperature", 1.0))
        if self.n_experts < 2 or hidden <= 0 or gate_hidden <= 0 or self.temperature <= 0:
            raise ValueError("experts >= 2 and positive hidden sizes/temperature are required")
        self.expert_encoders = nn.ModuleList([
            nn.Sequential(nn.Linear(n_features, hidden), nn.SiLU()) for _ in range(self.n_experts)
        ])
        self.expert_task_heads = nn.ModuleList([
            nn.ModuleList([nn.Linear(hidden, 1), nn.Linear(hidden, 1)]) for _ in range(self.n_experts)
        ])
        self.task_gates = nn.ModuleList([
            nn.Sequential(nn.Linear(n_features, gate_hidden), nn.SiLU(), nn.Linear(gate_hidden, self.n_experts))
            for _ in range(2)
        ])
        # Begin close to a uniform mixture without disabling gate gradients.
        for gate in self.task_gates:
            nn.init.normal_(gate[-1].weight, mean=0.0, std=0.02)
            nn.init.zeros_(gate[-1].bias)

    def mixture_weights(self, x: Tensor) -> Tensor:
        """Return (N, 2 targets, K experts), including for gate diagnostics."""
        self._check_input(x)
        gate_input = torch.zeros_like(x) if self.gate_constant else x
        return torch.stack([
            (gate(gate_input) / self.temperature).softmax(dim=-1) for gate in self.task_gates
        ], dim=1)

    def forward(self, x: Tensor) -> Tensor:
        self._check_input(x)
        expert_outputs = []
        for encoder, heads in zip(self.expert_encoders, self.expert_task_heads):
            hidden = encoder(x)
            expert_outputs.append(torch.cat([head(hidden) for head in heads], dim=1))
        # Both training and deployment use the complete soft mixture; there
        # is no argmax routing, true-label regime, or post-fit amplitude change.
        predictions = torch.stack(expert_outputs, dim=-1)
        self._last_auxiliary = x.new_zeros(())
        return (predictions * self.mixture_weights(x)).sum(dim=-1)


class StructuredBasisPC(_PCBase):
    """Task-motivated low-dimensional basis tokens instead of all-input reconstruction.

    Indices and pairs are frozen in the proposal. Inputs are standardized using
    fitting rows by the worker. No labels, parent predictions or query statistics
    enter latent inference. Product coordinates are bounded in both fit/deploy.
    """

    def __init__(self, config: Mapping[str, Any], n_features: int):
        super().__init__(config, n_features)
        indices = list(map(int, config["signal_indices"]))
        pairs = [tuple(map(int, pair)) for pair in config["signal_pairs"]]
        if not indices or len(set(indices)) != len(indices) or any(not 0 <= i < n_features for i in indices):
            raise ValueError("Invalid fixed signal indices")
        if any(len(pair) != 2 or any(not 0 <= i < n_features for i in pair) for pair in pairs):
            raise ValueError("Invalid fixed signal pairs")
        self.register_buffer("signal_indices", torch.tensor(indices, dtype=torch.long))
        self.pairs = pairs
        self.tokens = len(indices) + len(pairs)
        self.dim = int(config.get("dim", 8))
        self.basis_encoder = nn.Sequential(nn.Linear(2, self.dim), nn.SiLU())
        self.identity = nn.Parameter(torch.randn(self.tokens, self.dim) * .05)
        if config.get("use_attention", False):
            layer = nn.TransformerEncoderLayer(self.dim, 2, 2*self.dim, dropout=.05,
                                                activation="gelu", batch_first=True, norm_first=True)
            self.attention = nn.TransformerEncoder(layer, 1, enable_nested_tensor=False)
        else:
            self.attention = nn.Identity()
        self.decoder_weight = nn.Parameter(torch.randn(self.tokens, self.dim, 2) / math.sqrt(self.dim))
        self.decoder_bias = nn.Parameter(torch.zeros(self.tokens, 2))
        self.top_down = nn.Linear(self.dim, self.dim)
        self.task_heads = nn.ModuleList([nn.Linear(self.tokens*self.dim, 1) for _ in range(2)])

    def forward_with_steps(self, x: Tensor, steps: int) -> Tensor:
        self._check_input(x)
        if steps < 0:
            raise ValueError("steps must be non-negative")
        values = x.index_select(1, self.signal_indices)
        if self.pairs:
            products = torch.stack([torch.tanh(x[:, a])*torch.tanh(x[:, b]) for a,b in self.pairs], dim=1)
            values = torch.cat([values, products], dim=1)
        basis = torch.stack([values, torch.tanh(values)], dim=-1)
        initial = self.attention(self.basis_encoder(basis)+self.identity)
        state = initial
        upper_initial = initial.mean(1)
        upper = upper_initial
        for _ in range(steps):
            reconstruction = torch.einsum("ntd,tdc->ntc", state, self.decoder_weight)+self.decoder_bias
            reconstruction_gradient = torch.einsum("ntc,tdc->ntd", reconstruction-basis, self.decoder_weight)/2
            sg, ug = self._hierarchy_gradients(state, initial, upper, upper_initial, self.identity, self.top_down)
            state, upper = self._update(state, sg+reconstruction_gradient), self._update(upper, ug)
        reconstruction = torch.einsum("ntd,tdc->ntc", state, self.decoder_weight)+self.decoder_bias
        self._last_auxiliary = F.mse_loss(reconstruction, basis)
        flat = state.flatten(1)
        return torch.cat([head(flat) for head in self.task_heads], dim=1)


def make_model(config: Mapping[str, Any], n_features: int) -> StructuralModel:
    """Build a model without changing process RNG, thread counts, or devices."""
    family = str(config.get("family", "linear"))
    classes = {
        "linear": LinearControl,
        "field_attention_pc": FieldAttentionPC,
        "predictive_coding": GroupPredictiveCoding,
        "group_attention_pc": GroupPredictiveCoding,
        "t2_interaction": T2Interaction,
        "conditional_experts": ConditionalExperts,
        "structured_basis_pc": StructuredBasisPC,
        "structured_basis_attention_pc": StructuredBasisPC,
    }
    if family not in classes:
        raise ValueError(f"unknown model family {family!r}; expected one of {tuple(classes)}")
    model = classes[family](config, n_features)
    if config.get("zero_init_output", False):
        model.zero_initialize_output()
    return model
