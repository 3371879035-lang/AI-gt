"""Finite operator-level mixed supernet for the next admitted experiment.

This module is an engineering prototype only: it is not trained here and it
does not read query/test data.  It changes the operation grammar (product,
signed log-difference, and a fixed cubic residual basis) while retaining the
21 continuous fields, category indicator, log link, and Iron1/Time3 edge
quota used by the preceding topology line.  Architecture variables (alpha)
and ordinary operator coefficients are separate parameter sets.  A genotype
is extracted from alpha, then a fresh hard model is constructed without
copying supernet weights.
"""
from __future__ import annotations

import itertools
from typing import Iterable, Mapping

import torch
from torch import nn

PAIRS = tuple(itertools.combinations(range(21), 2))
OPS = ("product", "log_difference", "spline_residual")
QUOTA = (1, 3)


def signed_log1p(x: torch.Tensor) -> torch.Tensor:
    """Finite odd log transform, defined at zero and everywhere on R."""
    # ``sign(x)*log1p(abs(x))`` has a zero/undefined useful gradient at x=0.
    # This branch form has derivative one at the join while retaining the
    # exact odd finite transform.
    # Clamp inactive branches before evaluating log1p so CUDA never creates
    # NaNs for the unselected branch when x<-1.
    pos = torch.log1p(torch.clamp_min(x, 0))
    neg = -torch.log1p(torch.clamp_min(-x, 0))
    return torch.where(x >= 0, pos, neg)


def operator_values(z: torch.Tensor, pair_indices: torch.Tensor) -> torch.Tensor:
    """Return [batch, pair, 3] fixed basis values for selected pairs."""
    if z.ndim != 2 or z.shape[1] != 21:
        raise ValueError("z must have shape [batch,21]")
    if pair_indices.ndim != 2 or pair_indices.shape[1] != 2:
        raise ValueError("pair_indices must have shape [pairs,2]")
    u, v = z[:, pair_indices[:, 0]], z[:, pair_indices[:, 1]]
    product = u * v
    log_difference = signed_log1p(u) - signed_log1p(v)
    # A bounded fixed grid-free residual basis.  Its coefficients are learned,
    # while the basis itself is researcher-defined and never searched here.
    t = torch.tanh(u + v)
    # The third branch uses the first fixed spline basis value here; the full
    # three-term basis is contracted explicitly by ``spline_basis`` below.
    return torch.stack((product, log_difference, t), dim=-1)


def spline_basis(z: torch.Tensor, pair_indices: torch.Tensor) -> torch.Tensor:
    """Return [batch,pair,3] cubic residual basis for spline operators."""
    u, v = z[:, pair_indices[:, 0]], z[:, pair_indices[:, 1]]
    t = torch.tanh(u + v)
    return torch.stack((t, t.square(), t * t.square()), dim=-1)


def _stats(fit: Mapping[str, torch.Tensor]):
    raw = torch.as_tensor(fit["raw22"], dtype=torch.float32)
    y = torch.as_tensor(fit["targets"], dtype=torch.float32)
    if raw.ndim != 2 or tuple(raw.shape[1:]) != (22,) or y.shape != (len(raw), 2):
        raise ValueError("FIT packet must contain raw22[N,22] and targets[N,2]")
    if not bool(torch.isfinite(raw).all() and torch.isfinite(y).all()):
        raise ValueError("nonfinite FIT packet")
    if not bool((y > 0).all()):
        raise ValueError("positive targets required by log link")
    if not bool(((raw[:, 21] == 0) | (raw[:, 21] == 1)).all()):
        raise ValueError("spout must be encoded as 0/1")
    mean = raw[:, :21].mean(0)
    scale = raw[:, :21].std(0, unbiased=False).clamp_min(1e-8)
    units = y.abs().mean(0).clamp_min(1e-8)
    intercept = (y.mean(0) / units).log()
    return mean, scale, units, intercept


class MixedOperatorSupernet(nn.Module):
    """Soft operator/edge grammar with independent alpha and W parameters."""

    def __init__(self, fit: Mapping[str, torch.Tensor], seed: int = 742):
        super().__init__()
        mean, scale, units, intercept = _stats(fit)
        self.register_buffer("fit_mean", mean)
        self.register_buffer("fit_scale", scale)
        self.register_buffer("fit_units", units)
        self.register_buffer("pair_indices", torch.tensor(PAIRS, dtype=torch.long))
        self.register_buffer("quota", torch.tensor(QUOTA, dtype=torch.float32))
        self.register_buffer("seed", torch.tensor(int(seed), dtype=torch.long))
        # Ordinary weights W.  Each target has a main one-field coefficient,
        # and each pair/operator branch has a coefficient and intercept.
        self.main_weight = nn.Parameter(torch.zeros(2, 21))
        self.main_bias = nn.Parameter(torch.zeros(2))
        # product coefficient, log-difference coefficient, and three spline
        # coefficients (5 W values per target/pair); alpha remains [T,P,O].
        self.op_coeff = nn.Parameter(torch.zeros(2, 210, 5))
        self.op_bias = nn.Parameter(torch.zeros(2, 210, 3))
        self.intercept = nn.Parameter(intercept.clone())
        self.category = nn.Parameter(torch.zeros(2, 2))
        # Architecture variables alpha are explicitly disjoint from W.
        self.alpha = nn.Parameter(torch.zeros(2, 210, 3))

    def weight_parameters(self) -> list[nn.Parameter]:
        return [p for n, p in self.named_parameters() if n != "alpha"]

    def architecture_parameters(self) -> list[nn.Parameter]:
        return [self.alpha]

    def _z(self, raw22: torch.Tensor) -> torch.Tensor:
        raw = torch.as_tensor(raw22, dtype=self.fit_mean.dtype, device=self.fit_mean.device)
        if raw.ndim != 2 or raw.shape[1] != 22:
            raise ValueError("raw22 dimensions")
        if not bool(torch.isfinite(raw).all()):
            raise ValueError("nonfinite raw22")
        if not bool(((raw[:, 21] == 0) | (raw[:, 21] == 1)).all()):
            raise ValueError("spout must be encoded as 0/1")
        return (raw[:, :21] - self.fit_mean) / self.fit_scale

    def components(self, raw22: torch.Tensor, detach_alpha: bool = False):
        raw = torch.as_tensor(raw22, dtype=self.fit_mean.dtype, device=self.fit_mean.device)
        z = self._z(raw)
        category = self.category[raw[:, 21].long()]
        base = self.intercept[None, :] + category + self.main_bias[None, :] + z @ self.main_weight.T
        vals = operator_values(z, self.pair_indices)  # [N,210,3]
        spl = spline_basis(z, self.pair_indices)
        # The spline branch is a 3-term basis; product/log-difference use the
        # first scalar.  This is an explicit finite operator grammar.
        branch = torch.empty((len(z), 2, 210, 3), dtype=z.dtype, device=z.device)
        branch[..., 0] = vals[:, None, :, 0] * self.op_coeff[None, :, :, 0] + self.op_bias[None, :, :, 0]
        branch[..., 1] = vals[:, None, :, 1] * self.op_coeff[None, :, :, 1] + self.op_bias[None, :, :, 1]
        branch[..., 2] = (spl[:, None, :, :] * self.op_coeff[None, :, :, 2:5]).sum(-1) + self.op_bias[None, :, :, 2]
        a = self.alpha.detach() if detach_alpha else self.alpha
        # Hierarchical probabilities make the forward relaxation exactly agree
        # with extraction: pair probability is softmax over pair logits
        # logsumexp(op logits), and operator probability is local to that pair.
        pair_pi = a.logsumexp(-1).softmax(-1)
        op_pi = a.softmax(-1)
        pair_logits = a.logsumexp(-1)
        pair_mask = torch.zeros_like(pair_logits)
        for target, quota in enumerate(QUOTA):
            chosen = torch.topk(pair_logits[target], k=quota, largest=True, sorted=True).indices
            pair_mask[target, chosen] = 1.0
        # Forward values are exactly the same top-k pair mask used by hard
        # extraction.  Backward sees the smooth pair softmax as a surrogate,
        # while the mask sum is exactly Iron1/Time3 (no quota rescaling).
        pair_mask_st = pair_mask + (pair_pi - pair_pi.detach())
        op_mask = torch.zeros_like(op_pi)
        op_choice = op_pi.argmax(-1)
        op_mask.scatter_(-1, op_choice[..., None], 1.0)
        # Match the discrete operator identity in the forward pass while
        # retaining the local operator-softmax gradient as a surrogate.
        op_mask_st = op_mask + (op_pi - op_pi.detach())
        pi = pair_mask_st[:, :, None] * op_mask_st
        contribution = (pi[None, ...] * branch).sum((-1, -2))
        latent = base + contribution
        physical = latent.exp() * self.fit_units
        if not bool(torch.isfinite(physical).all()):
            raise FloatingPointError("nonfinite log-link output")
        return {"latent": latent, "physical": physical, "operator_values": vals,
                "branch": branch, "pair_pi": pair_pi, "pair_mask": pair_mask,
                "pair_mask_st": pair_mask_st, "op_mask": op_mask,
                "op_mask_st": op_mask_st, "pi": pi, "base": base}

    def forward(self, raw22: torch.Tensor, detach_alpha: bool = False) -> torch.Tensor:
        return self.components(raw22, detach_alpha)["physical"]


def _validate_genotype(genotype: Mapping) -> list[dict]:
    edges = list(genotype.get("edges", []))
    if tuple(genotype.get("quota", QUOTA)) != QUOTA or len(edges) != sum(QUOTA):
        raise ValueError("genotype must obey Iron1/Time3 quota")
    seen = set(); out = []
    for e in edges:
        t, pair_id, op = int(e["target"]), int(e["pair_id"]), str(e["operator"])
        if t not in (0, 1) or not 0 <= pair_id < len(PAIRS) or op not in OPS:
            raise ValueError("invalid genotype edge")
        key = (t, pair_id)
        if key in seen: raise ValueError("duplicate pair edge")
        seen.add(key); out.append({"target": t, "pair_id": pair_id, "operator": op,
                                   "fields": list(PAIRS[pair_id])})
    if tuple(sum(e["target"] == t for e in out) for t in (0, 1)) != QUOTA:
        raise ValueError("target quota mismatch")
    return sorted(out, key=lambda e: (e["target"], e["pair_id"]))


@torch.no_grad()
def extract_genotype(model: MixedOperatorSupernet) -> dict:
    """Select edges by alpha only; no targets or query packet are touched."""
    op_pi = model.alpha.softmax(-1)
    pair_score = model.alpha.logsumexp(-1).softmax(-1)
    op_idx = op_pi.argmax(-1)
    edges = []
    for target, quota in enumerate(QUOTA):
        # Same torch.topk tie behavior as the forward straight-through mask;
        # this avoids a hidden hard/soft tie-breaking mismatch.
        order = torch.topk(model.alpha.logsumexp(-1)[target], k=quota,
                           largest=True, sorted=True).indices
        for pair_id in order.tolist():
            edges.append({"target": target, "pair_id": pair_id,
                          "operator": OPS[int(op_idx[target, pair_id])],
                          "fields": list(PAIRS[pair_id]),
                          "alpha_probability": float(pair_score[target, pair_id])})
    return {"schema": "mixed_operator_genotype_v1", "quota": list(QUOTA),
            "operators": list(OPS), "edges": _validate_genotype({"quota": QUOTA, "edges": edges}),
            "selection": "alpha_only_pair_score_max_within_pair", "fresh_retraining_required": True}


class HardMixedOperatorModel(nn.Module):
    """Fresh discrete model; no supernet weights or alpha are copied."""

    def __init__(self, fit: Mapping[str, torch.Tensor], genotype: Mapping):
        super().__init__()
        mean, scale, units, intercept = _stats(fit)
        edges = _validate_genotype(genotype)
        self.register_buffer("fit_mean", mean); self.register_buffer("fit_scale", scale)
        self.register_buffer("fit_units", units); self.register_buffer("pair_indices", torch.tensor([PAIRS[e["pair_id"]] for e in edges], dtype=torch.long))
        self.register_buffer("pair_targets", torch.tensor([e["target"] for e in edges], dtype=torch.long))
        self.register_buffer("operator_ids", torch.tensor([OPS.index(e["operator"]) for e in edges], dtype=torch.long))
        self.main_weight = nn.Parameter(torch.zeros(2, 21)); self.main_bias = nn.Parameter(torch.zeros(2))
        self.intercept = nn.Parameter(intercept.clone()); self.category = nn.Parameter(torch.zeros(2, 2))
        self.edge_coeff = nn.Parameter(torch.zeros(len(edges), 3)); self.edge_bias = nn.Parameter(torch.zeros(len(edges)))

    def forward(self, raw22: torch.Tensor) -> torch.Tensor:
        raw = torch.as_tensor(raw22, dtype=self.fit_mean.dtype, device=self.fit_mean.device)
        if raw.ndim != 2 or raw.shape[1] != 22 or not bool(torch.isfinite(raw).all()):
            raise ValueError("raw22 dimensions/nonfinite")
        if not bool(((raw[:, 21] == 0) | (raw[:, 21] == 1)).all()):
            raise ValueError("spout must be encoded as 0/1")
        z = (raw[:, :21] - self.fit_mean) / self.fit_scale
        category = self.category[raw[:, 21].long()]
        latent = self.intercept[None, :] + category + self.main_bias[None, :] + z @ self.main_weight.T
        u, v = z[:, self.pair_indices[:, 0]], z[:, self.pair_indices[:, 1]]
        product, logdiff = u * v, signed_log1p(u) - signed_log1p(v)
        t = torch.tanh(u + v); spline = torch.stack((t, t.square(), t * t.square()), -1)
        base_op = torch.where(self.operator_ids[None, :] == 0, product, logdiff)
        edge_out = torch.where(self.operator_ids[None, :] == 2,
                               (spline * self.edge_coeff[None, :, :]).sum(-1),
                               base_op * self.edge_coeff[None, :, 0]) + self.edge_bias[None, :]
        added = torch.stack([
            edge_out[:, self.pair_targets == target].sum(-1) for target in (0, 1)
        ], dim=1)
        latent = latent + added
        out = latent.exp() * self.fit_units
        if not bool(torch.isfinite(out).all()): raise FloatingPointError("nonfinite hard output")
        return out


def create_hard_model(fit: Mapping[str, torch.Tensor], genotype: Mapping) -> HardMixedOperatorModel:
    return HardMixedOperatorModel(fit, genotype)
