"""CTES/DPSR fit-local dual-target model scaffold.

This module is intentionally source-only.  It does not load deployment models,
open test labels, or launch workers.  A runner must first satisfy the nested
OOF token contract in ``PROTOCOL.md`` and write a separate freeze record.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
import torch
from torch import nn


@dataclass(frozen=True)
class TokenContract:
    """Immutable row-boundary contract for expert-token construction."""

    fit_rows: tuple[int, ...]
    query_rows: tuple[int, ...]
    source_hashes: tuple[str, ...]
    data_hash: str

    def validate(self) -> None:
        fit = set(self.fit_rows)
        query = set(self.query_rows)
        if not fit or not query:
            raise ValueError("fit_rows and query_rows must both be nonempty")
        if len(fit) != len(self.fit_rows) or len(query) != len(self.query_rows):
            raise ValueError("row identities must be unique")
        if fit & query:
            raise ValueError("fit/query row overlap")
        if not self.data_hash or len(self.data_hash) != 64:
            raise ValueError("data_hash must be a SHA256 hex digest")
        if not self.source_hashes or any(len(h) != 64 for h in self.source_hashes):
            raise ValueError("all source hashes must be SHA256 hex digests")


def validate_oof_partitions(
    outer_train: Sequence[int],
    held_parts: Iterable[Sequence[int]],
) -> None:
    """Prove that every outer-train row is held exactly once for OOF tokens."""

    train = set(map(int, outer_train))
    parts = [set(map(int, part)) for part in held_parts]
    if not train or not parts:
        raise ValueError("empty outer_train or held_parts")
    if any(not part <= train for part in parts):
        raise ValueError("OOF held rows escape outer_train")
    if sum(map(len, parts)) != len(train):
        raise ValueError("OOF held rows do not cover outer_train exactly once")
    union: set[int] = set()
    for part in parts:
        if union & part:
            raise ValueError("OOF held partitions overlap")
        union |= part
    if union != train:
        raise ValueError("OOF held partitions are not an exact cover")


def assemble_expert_tokens(
    time_expert_log: np.ndarray,
    iron_parent_log: np.ndarray,
    time_aggregate_log: np.ndarray,
    type_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Create a label-free token tensor and token type ids.

    ``time_expert_log`` is ``[rows, experts]`` and all other log arrays are
    ``[rows]``.  The function performs no fitting and accepts no labels.  The
    first token is the fold-local iron parent, the next tokens are the time
    experts, and the final token is the fold-local E235 time aggregate.
    """

    t = np.asarray(time_expert_log, dtype=np.float32)
    iron = np.asarray(iron_parent_log, dtype=np.float32).reshape(-1)
    aggregate = np.asarray(time_aggregate_log, dtype=np.float32).reshape(-1)
    ids = np.asarray(type_ids, dtype=np.int64).reshape(-1)
    if t.ndim != 2 or t.shape[0] == 0:
        raise ValueError("time_expert_log must be nonempty [rows,experts]")
    n, experts = t.shape
    if iron.shape != (n,) or aggregate.shape != (n,):
        raise ValueError("parent and aggregate token widths do not match")
    if ids.shape != (experts + 2,):
        raise ValueError("type_ids must contain iron + experts + aggregate ids")
    values = np.concatenate([iron[:, None], t, aggregate[:, None]], axis=1)
    if not np.isfinite(values).all():
        raise ValueError("nonfinite token value")
    return values, ids


class CrossTargetExpertState(nn.Module):
    """Direct absolute dual-target predictor over expert-state tokens.

    The parent outputs are input tokens and an identity control can be scored
    separately.  The candidate head predicts both targets directly in log
    coordinates; it does not add a residual to a parent prediction.
    """

    def __init__(self, token_types: int, d_model: int = 16, pool: str = "attention", head_style: str = "mlp", token_norm: bool = True):
        super().__init__()
        if token_types < 3:
            raise ValueError("at least iron, one expert and aggregate tokens required")
        if d_model not in (8, 16):
            raise ValueError("d_model is a finite structural choice: 8 or 16")
        if pool not in ("gated", "attention"):
            raise ValueError("pool must be gated or attention")
        if head_style not in ("linear", "mlp"):
            raise ValueError("head_style must be linear or mlp")
        self.pool = pool
        self.token_proj = nn.Linear(1, d_model)
        self.type_embedding = nn.Embedding(token_types, d_model)
        self.norm = nn.LayerNorm(d_model) if token_norm else nn.Identity()
        self.query = nn.Parameter(torch.zeros(2, d_model))
        if pool == "attention":
            self.cross = nn.MultiheadAttention(d_model, num_heads=1, batch_first=True)
            self.gate = None
        else:
            self.cross = None
            self.gate = nn.Sequential(nn.Linear(d_model, d_model), nn.Sigmoid())
        if head_style == "linear":
            self.head = nn.ModuleList([nn.Linear(d_model, 1) for _ in range(2)])
        else:
            self.head = nn.ModuleList(
                [nn.Sequential(nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, 1)) for _ in range(2)]
            )

    def forward(self, token_values: torch.Tensor, token_type_ids: torch.Tensor) -> torch.Tensor:
        if token_values.ndim != 3 or token_values.shape[-1] != 1:
            raise ValueError("token_values must be [batch,tokens,1]")
        if token_type_ids.ndim != 1 or token_type_ids.shape[0] != token_values.shape[1]:
            raise ValueError("token_type_ids width mismatch")
        h = self.token_proj(token_values) + self.type_embedding(token_type_ids)[None]
        h = self.norm(h)
        q = self.query[None].expand(token_values.shape[0], -1, -1)
        if self.cross is not None:
            pooled, _ = self.cross(q, h, h, need_weights=False)
        else:
            context = (h * self.gate(h)).mean(dim=1, keepdim=True)
            pooled = q + context
        return torch.cat([head(pooled[:, i]) for i, head in enumerate(self.head)], dim=1)


class ParentRelativeDualHead(nn.Module):
    """Parent-anchored decoder with direct dual-target log coordinates.

    At initialization the bounded adjustment is zero, reproducing the exact
    fold-local parent.  The decoder is trained jointly from fit-only tokens;
    it is not a post-hoc coefficient or a fixed prediction blend.
    """

    def __init__(self, token_types: int, d_model: int = 16, pool: str = "attention", scale: float = 0.08, head_style: str = "mlp", token_norm: bool = True):
        super().__init__()
        if scale <= 0 or not np.isfinite(scale):
            raise ValueError("scale must be finite and positive")
        self.encoder = CrossTargetExpertState(token_types, d_model=d_model, pool=pool, head_style=head_style, token_norm=token_norm)
        self.scale = float(scale)
        # Keep the exact parent at epoch zero.  The identity coordinate is the
        # parent token; trainable heads open only after the first update.
        for head in self.encoder.head:
            last = head[-1] if isinstance(head, nn.Sequential) else head
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)

    def forward(self, token_values: torch.Tensor, token_type_ids: torch.Tensor, parent_log: torch.Tensor) -> torch.Tensor:
        if parent_log.ndim != 2 or parent_log.shape[-1] != 2:
            raise ValueError("parent_log must be [batch,2]")
        delta = torch.tanh(self.encoder(token_values, token_type_ids)) * self.scale
        return parent_log + delta


def positive_prediction(log_output: torch.Tensor, log_center: torch.Tensor) -> torch.Tensor:
    """Map direct log outputs to positive physical targets."""

    if log_output.shape[-1] != 2 or log_center.shape != (2,):
        raise ValueError("expected dual-target log output and two centers")
    return torch.exp(torch.clamp(log_output + log_center[None], -25.0, 25.0))
