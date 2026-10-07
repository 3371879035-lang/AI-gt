from __future__ import annotations

"""Finite categorical graph search and from-scratch dual-target predictor.

This module is a source-only implementation scaffold.  It intentionally does
not open official data, start a worker, or train when executed as a script.
Before calling ``grpo_search`` an external root gate must bind the packet,
source, fold, and label boundary.  The search grammar is finite and structural:
it changes shared versus target-split paths and the cross-feature pair edges;
seed, optimizer, hidden width, and operator family are fixed.

The implementation reuses the audited finite pair operator from ``vendor`` as
the operator definition only.  No trained parameter, checkpoint, prediction,
query row, or official label is imported from that payload.
"""
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any, Iterable, Sequence
import hashlib
import json
import math

import torch
from torch import nn

FEATURE_NAMES = (
    "air_volume", "cold_air_press", "hot_air_press", "oxygen", "hot_air_temp",
    "coal_rate", "humidity", "gas_rate", "furnace_top_press", "upper_press_diff",
    "lower_press_diff", "total_press_diff", "air_press_ratio", "furnace_top_temp_avg",
    "air_speed", "furnace_throat_temp", "pig", "all_quality", "consumption",
    "fuel_rate", "coke_rate",
)
PAIR_IDS = tuple(combinations(range(len(FEATURE_NAMES)), 2))
OPERATOR = "pair_mlp_2_20_20_1_relu"
SEED = 742
HIDDEN = 20
PAIR_QUOTA = (1, 1)  # One target-specific cross edge per target; never searched.


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def require_root_gate(path: str | Path) -> dict[str, Any]:
    """Require an explicit approved protocol root before any scientific call."""
    gate = json.loads(Path(path).read_text(encoding="utf-8"))
    if gate.get("status") != "ROOT_APPROVED_GRPO_ARCHITECTURE_V1":
        raise RuntimeError("ROOT_GATE_REQUIRED: scientific launch is not approved")
    required = {"ready_sha256", "dataset_sha256", "source_sha256", "fold_scope", "label_boundary"}
    if not required.issubset(gate):
        raise RuntimeError("ROOT_GATE_REQUIRED: incomplete source/data/label binding")
    if gate.get("query_truth_absent_from_fit_worker") is not True:
        raise RuntimeError("ROOT_GATE_REQUIRED: query truth boundary is not approved")
    return gate


@dataclass(frozen=True)
class GraphSpec:
    """One member of the fixed graph grammar.

    ``mode`` chooses one shared main path or two target-specific paths.  A
    shared graph has one pair edge used by both targets plus one target edge per
    target; a split graph has one target edge per target and a second target
    edge per target.  Every edge is an unordered pair from the fixed 210-pair
    universe.  Pair MLP width/depth and the log link are fixed.
    """

    mode: str
    shared_pair: int | None
    iron_pairs: tuple[int, ...]
    time_pairs: tuple[int, ...]

    def __post_init__(self) -> None:
        if self.mode not in ("shared", "split"):
            raise ValueError("mode must be shared or split")
        all_edges = list(self.iron_pairs) + list(self.time_pairs)
        if self.shared_pair is not None:
            all_edges.append(self.shared_pair)
        if self.mode == "shared" and self.shared_pair is None:
            raise ValueError("shared graph needs a shared cross-feature edge")
        if self.mode == "split" and self.shared_pair is not None:
            raise ValueError("split graph cannot have a shared edge")
        if len(self.iron_pairs) != PAIR_QUOTA[0] or len(self.time_pairs) != PAIR_QUOTA[1]:
            raise ValueError("exactly one target edge per target is fixed")
        if any(e < 0 or e >= len(PAIR_IDS) for e in all_edges):
            raise ValueError("pair id outside finite grammar")
        if len(set(all_edges)) != len(all_edges):
            raise ValueError("duplicate graph edge")

    @property
    def edges(self) -> tuple[tuple[int, int | None], ...]:
        out: list[tuple[int, int | None]] = []
        if self.shared_pair is not None:
            out.append((2, self.shared_pair))
        out.extend([(0, e) for e in self.iron_pairs])
        out.extend([(1, e) for e in self.time_pairs])
        return tuple(out)

    def as_dict(self) -> dict[str, Any]:
        def edge(e: int) -> dict[str, Any]:
            j, k = PAIR_IDS[e]
            return {"pair_id": e, "fields": [j, k],
                    "feature_names": [FEATURE_NAMES[j], FEATURE_NAMES[k]],
                    "operator": OPERATOR}
        return {"schema": "grpo_structural_graph_v1", "mode": self.mode,
                "shared": None if self.shared_pair is None else edge(self.shared_pair),
                "iron": [edge(e) for e in self.iron_pairs],
                "time": [edge(e) for e in self.time_pairs],
                "fixed_quota": list(PAIR_QUOTA)}


class CategoricalGraphGenerator(nn.Module):
    """Learned categorical generator over finite path and pair decisions."""

    def __init__(self) -> None:
        super().__init__()
        self.mode_logits = nn.Parameter(torch.zeros(2))  # shared, split
        self.shared_pair_logits = nn.Parameter(torch.zeros(len(PAIR_IDS)))
        self.iron_pair_logits = nn.Parameter(torch.zeros(len(PAIR_IDS)))
        self.time_pair_logits = nn.Parameter(torch.zeros(len(PAIR_IDS)))

    def distributions(self) -> tuple[torch.distributions.Categorical, ...]:
        return tuple(torch.distributions.Categorical(logits=x) for x in (
            self.mode_logits, self.shared_pair_logits, self.iron_pair_logits,
            self.time_pair_logits))

    def sample(self, *, generator: torch.Generator | None = None,
               deterministic: bool = False) -> tuple[GraphSpec, torch.Tensor]:
        # torch.Categorical.sample does not accept a generator on all supported
        # versions, so use logits multinomial explicitly for reproducibility.
        logits = [self.mode_logits, self.shared_pair_logits, self.iron_pair_logits,
                  self.time_pair_logits]
        chosen: list[torch.Tensor] = []
        logp = torch.zeros((), dtype=self.mode_logits.dtype, device=self.mode_logits.device)
        def draw(value: torch.Tensor, forbidden: set[int] = set()) -> torch.Tensor:
            masked = value.clone()
            if forbidden:
                masked[list(forbidden)] = -torch.inf
            p = masked.softmax(-1)
            return p.argmax() if deterministic else torch.multinomial(p, 1, generator=generator)[0]
        # Mode is unconditional. Pair categories are sampled conditionally on
        # already selected edges so every emitted graph is legal and the
        # recorded log probability is the probability of that exact graph.
        idx = draw(logits[0]); chosen.append(idx); logp = logp + logits[0].log_softmax(-1)[idx]
        mode = "shared" if int(idx) == 0 else "split"
        forbidden: set[int] = set()
        if mode == "shared":
            idx = draw(logits[1]); chosen.append(idx); logp = logp + logits[1].log_softmax(-1)[idx]
            shared = int(idx); forbidden.add(shared)
        else:
            chosen.append(torch.tensor(0, dtype=torch.long, device=logits[1].device)); shared = None
        idx = draw(logits[2], forbidden); chosen.append(idx)
        masked_iron = logits[2].clone(); masked_iron[list(forbidden)] = -torch.inf
        logp = logp + masked_iron.log_softmax(-1)[idx]
        iron = (int(idx),); forbidden.add(iron[0])
        idx = draw(logits[3], forbidden); chosen.append(idx)
        # The conditional draw has a masked categorical normalizer.
        masked = logits[3].clone(); masked[list(forbidden)] = -torch.inf
        logp = logp + masked.log_softmax(-1)[idx]
        time = int(idx)
        return GraphSpec(mode, shared, iron, (time,)), logp


class PairMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2, HIDDEN), nn.ReLU(),
                                 nn.Linear(HIDDEN, HIDDEN), nn.ReLU(),
                                 nn.Linear(HIDDEN, 1))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z).squeeze(-1)


class DualTargetPredictor(nn.Module):
    """Fresh dual-target positive predictor for one frozen GraphSpec."""

    def __init__(self, graph: GraphSpec, mean: torch.Tensor, scale: torch.Tensor,
                 units: torch.Tensor, category_index: int = 21) -> None:
        super().__init__()
        if mean.shape != (21,) or scale.shape != (21,) or units.shape != (2,):
            raise ValueError("statistics must be 21/21/2")
        self.graph = graph
        self.register_buffer("fit_mean", mean.detach().float().clone())
        self.register_buffer("fit_scale", scale.detach().float().clamp_min(1e-8).clone())
        self.register_buffer("fit_units", units.detach().float().clone())
        self.category_index = int(category_index)
        self.spout = nn.Parameter(torch.zeros(2, 2))
        self.intercept = nn.Parameter(torch.zeros(2))
        if graph.mode == "shared":
            self.shared = nn.Sequential(nn.Linear(21, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, HIDDEN), nn.ReLU())
            self.heads = nn.ModuleList([nn.Linear(HIDDEN, 1), nn.Linear(HIDDEN, 1)])
            self.split = nn.ModuleList()
        else:
            self.shared = nn.Identity()
            self.heads = nn.ModuleList()
            self.split = nn.ModuleList([
                nn.Sequential(nn.Linear(21, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, 1)),
                nn.Sequential(nn.Linear(21, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, 1)),
            ])
        # One pair module per structural edge. Modules are created from scratch
        # after a graph is frozen; there is no supernet/checkpoint inheritance.
        self.pairs = nn.ModuleDict({str(e): PairMLP() for _, e in graph.edges if e is not None})

    def forward(self, raw22: torch.Tensor) -> torch.Tensor:
        if raw22.ndim != 2 or raw22.shape[1] != 22:
            raise ValueError("raw22 must be [N,22]")
        z = (raw22[:, :21] - self.fit_mean) / self.fit_scale
        cat = raw22[:, self.category_index].long()
        if not bool(((cat == 0) | (cat == 1)).all()):
            raise ValueError("spout must be encoded 0/1")
        if self.graph.mode == "shared":
            h = self.shared(z)
            latent = torch.stack([self.heads[t](h).squeeze(-1) for t in range(2)], -1)
        else:
            latent = torch.stack([self.split[t](z).squeeze(-1) for t in range(2)], -1)
        latent = latent + self.intercept + self.spout[cat]
        if self.graph.shared_pair is not None:
            j, k = PAIR_IDS[self.graph.shared_pair]
            v = self.pairs[str(self.graph.shared_pair)](z[:, [j, k]])
            latent = latent + v[:, None]
        for t, pairs in enumerate((self.graph.iron_pairs, self.graph.time_pairs)):
            for e in pairs:
                j, k = PAIR_IDS[e]
                latent[:, t] = latent[:, t] + self.pairs[str(e)](z[:, [j, k]])
        pred = latent.exp() * self.fit_units
        if not bool(torch.isfinite(pred).all()) or not bool((pred > 0).all()):
            raise FloatingPointError("positive log-link decode failed")
        return pred


def fit_from_scratch(raw22: torch.Tensor, targets: torch.Tensor, graph: GraphSpec,
                     *, updates: int = 500, batch_size: int = 128, seed: int = SEED) -> DualTargetPredictor:
    """Train one graph from scratch; only call after root-gate validation."""
    if updates <= 0 or batch_size <= 0 or seed != SEED:
        raise ValueError("fixed positive updates/batch and seed742 required")
    if raw22.ndim != 2 or raw22.shape[1] != 22 or not bool(torch.isfinite(raw22).all()):
        raise ValueError("raw22 must be finite [N,22]")
    if not bool(((raw22[:, 21] == 0) | (raw22[:, 21] == 1)).all()):
        raise ValueError("caller must recode official spout_no 1/2 to 0/1 in FIT capsule")
    if targets.ndim != 2 or targets.shape[1] != 2 or len(targets) != len(raw22) or not bool((targets > 0).all()):
        raise ValueError("positive dual targets required")
    torch.manual_seed(seed)
    mean, scale = raw22[:, :21].float().mean(0), raw22[:, :21].float().std(0, unbiased=False)
    units = targets.float().abs().mean(0)
    model = DualTargetPredictor(graph, mean, scale, units)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, betas=(0.9, 0.999), weight_decay=0.0)
    order = torch.arange(len(raw22))
    gen = torch.Generator().manual_seed(seed)
    for _ in range(updates):
        idx = order[torch.randperm(len(order), generator=gen)[:min(batch_size, len(order))]]
        pred = model(raw22[idx])
        loss = ((pred - targets[idx]).abs() / model.fit_units).mean()
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
    return model


def wmape(pred: torch.Tensor, truth: torch.Tensor) -> torch.Tensor:
    return (pred - truth).abs().sum(0) / truth.abs().sum(0)


def grpo_group_update(generator: CategoricalGraphGenerator, log_probs: torch.Tensor,
                      rewards: torch.Tensor, optimizer: torch.optim.Optimizer,
                      *, clip_eps: float = 0.2) -> dict[str, float]:
    """One fixed GRPO-style group-relative categorical update.

    Rewards are only accepted from a caller that has already sealed predictor
    outputs and passed the root gate.  Group-relative normalization prevents a
    raw metric scale from becoming an implicit structural hyperparameter.
    """
    if log_probs.ndim != 1 or rewards.shape != log_probs.shape or len(rewards) < 2:
        raise ValueError("group requires >=2 graph rewards")
    adv = (rewards - rewards.mean()) / rewards.std(unbiased=False).clamp_min(1e-8)
    ratio = torch.exp(log_probs - log_probs.detach())
    clipped = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps)
    objective = torch.minimum(ratio * adv.detach(), clipped * adv.detach()).mean()
    loss = -objective
    optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
    return {"group_reward_mean": float(rewards.mean()), "group_reward_std": float(rewards.std(unbiased=False)),
            "advantage_mean": float(adv.mean()), "loss": float(loss.detach())}


def grpo_search(*, fit_A: dict[str, torch.Tensor], fit_B: dict[str, torch.Tensor],
                 generator: CategoricalGraphGenerator, root_gate: str | Path,
                 groups: int = 1, group_size: int = 4, predictor_updates: int = 500) -> list[dict[str, Any]]:
    """Bounded architecture search callable; intentionally gated and unlaunched.

    ``fit_A`` trains fresh predictors; ``fit_B`` supplies architecture rewards.
    No query/outer rows are accepted by this callable.  The caller must save
    graph specs, prediction hashes, and reward receipts before each update.
    """
    require_root_gate(root_gate)
    if groups <= 0 or group_size < 2 or predictor_updates <= 0:
        raise ValueError("finite positive GRPO budget required")
    required = {"raw22", "targets"}
    if set(fit_A) != required or set(fit_B) != required:
        raise ValueError("FIT capsules must contain only raw22 and targets")
    if len(fit_A["raw22"]) == 0 or len(fit_B["raw22"]) == 0:
        raise ValueError("empty FIT capsule")
    opt = torch.optim.Adam(generator.parameters(), lr=3e-4, betas=(0.5, 0.999), weight_decay=0.0)
    rng = torch.Generator().manual_seed(SEED)
    receipts: list[dict[str, Any]] = []
    for group in range(groups):
        specs, lp, scores = [], [], []
        for _ in range(group_size):
            graph, logp = generator.sample(generator=rng)
            model = fit_from_scratch(fit_A["raw22"], fit_A["targets"], graph, updates=predictor_updates)
            with torch.inference_mode():
                score = -wmape(model(fit_B["raw22"]), fit_B["targets"]).sum()
            specs.append(graph.as_dict()); lp.append(logp); scores.append(score)
        log_probs = torch.stack(lp); rewards = torch.stack(scores)
        update = grpo_group_update(generator, log_probs, rewards, opt)
        receipts.append({"group": group, "graphs": specs, "rewards": rewards.detach().tolist(), "update": update})
    return receipts


if __name__ == "__main__":
    raise SystemExit("source-only scaffold: verify ROOT_GATE before calling grpo_search; no training launched")
