from __future__ import annotations
from dataclasses import dataclass, field, asdict, replace
from typing import Any, Mapping
import hashlib, json

COSMETIC_KEYS = {"note", "lineage", "display_name", "created_at", "parent_label"}


def _clean(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _clean(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0])) if str(k) not in COSMETIC_KEYS}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, set):
        return sorted(_clean(v) for v in value)
    return value


def recipe_fingerprint(recipe: Mapping[str, Any]) -> str:
    payload = json.dumps(_clean(dict(recipe)), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class DiscoveryNode:
    node_id: str
    parent_node_ids: tuple[str, ...] = ()
    round_id: str = ""
    proposal_component: str = "unknown"
    hypothesis: str = ""
    recipe: Mapping[str, Any] = field(default_factory=dict)
    risk_lane: str = "unknown"
    family: str = "unknown"
    targets: tuple[str, ...] = ()
    split_id: str = ""
    cost: float = 0.0
    launched_at: float | None = None
    completed_at: float | None = None
    status: str = "unknown"
    score_gain: float | None = None
    worst_gain: float | None = None
    positive_fraction: float | None = None
    solver_warnings: tuple[str, ...] = ()
    history_quality: str = "realized"
    artifact_refs: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.status not in {"completed", "rejected", "unknown"}:
            raise ValueError(f"invalid status: {self.status}")
        if self.status == "unknown" and self.score_gain is not None:
            raise ValueError("unknown nodes cannot have score_gain")
        if self.status != "unknown" and self.completed_at is None and self.history_quality != "historical_partial":
            raise ValueError("realized completed/rejected nodes require completed_at")
        object.__setattr__(self, "parent_node_ids", tuple(self.parent_node_ids))
        object.__setattr__(self, "targets", tuple(self.targets))
        object.__setattr__(self, "solver_warnings", tuple(self.solver_warnings))
        object.__setattr__(self, "artifact_refs", tuple(self.artifact_refs))

    @property
    def fingerprint(self) -> str:
        return recipe_fingerprint(self.recipe)

    @classmethod
    def simple(
        cls,
        node_id: str,
        *,
        parents: tuple[str, ...] = (),
        status: str = "unknown",
        score_gain: float | None = None,
        launched_at: float | None = None,
        completed_at: float | None = None,
        cost: float = 0.0,
        recipe: Mapping[str, Any] | None = None,
        proposal_component: str = "unknown",
        risk_lane: str = "unknown",
        family: str = "unknown",
        history_quality: str = "realized",
    ) -> "DiscoveryNode":
        return cls(
            node_id=node_id,
            parent_node_ids=parents,
            recipe={} if recipe is None else recipe,
            status=status,
            score_gain=score_gain,
            launched_at=launched_at,
            completed_at=completed_at,
            cost=cost,
            proposal_component=proposal_component,
            risk_lane=risk_lane,
            family=family,
            history_quality=history_quality,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "DiscoveryNode":
        x = dict(d)
        for k in ("parent_node_ids", "targets", "solver_warnings", "artifact_refs"):
            if k in x:
                x[k] = tuple(x[k])
        return cls(**x)


@dataclass(frozen=True)
class DiscoveryTree:
    tree_id: str
    nodes: tuple[DiscoveryNode, ...]
    history_quality: str = "realized"

    def __post_init__(self) -> None:
        ids = [n.node_id for n in self.nodes]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate node_id")
        known = set(ids)
        for n in self.nodes:
            missing = [p for p in n.parent_node_ids if p not in known]
            if missing and self.history_quality != "historical_partial":
                raise ValueError(f"missing parents for {n.node_id}: {missing}")
        object.__setattr__(self, "nodes", tuple(self.nodes))

    def by_id(self) -> dict[str, DiscoveryNode]:
        return {n.node_id: n for n in self.nodes}

    @classmethod
    def chain(cls, triples: list[tuple[str, float, float]]) -> "DiscoveryTree":
        nodes=[]
        parent=()
        t=0.0
        for node_id,cost,gain in triples:
            nodes.append(DiscoveryNode.simple(node_id, parents=parent, status="completed", score_gain=gain, launched_at=t, completed_at=t+0.5, cost=cost, recipe={"chain_node": node_id}))
            parent=(node_id,)
            t+=1.0
        return cls("chain", tuple(nodes))

    def to_dict(self) -> dict[str, Any]:
        return {"tree_id": self.tree_id, "history_quality": self.history_quality, "nodes": [n.to_dict() for n in self.nodes]}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "DiscoveryTree":
        return cls(str(d["tree_id"]), tuple(DiscoveryNode.from_dict(n) for n in d["nodes"]), str(d.get("history_quality", "realized")))


DEFAULT_ISLANDS = {
    "conservative": 0.15,
    "aggressive": 0.15,
    "independent_origin": 0.15,
    "time_attack": 0.15,
    "iron_attack": 0.10,
    "symbolic": 0.10,
    "portfolio": 0.20,
}

@dataclass(frozen=True)
class Policy:
    policy_id: str
    island_budget: Mapping[str, float]
    parent_rule: str = "ucb"
    epsilon: float = 0.25
    ucb_bonus: float = 0.003
    novelty_weight: float = 0.2
    edit_radius: int = 2
    max_nodes: int = 24
    stall_patience: int = 4
    min_high_risk_share: float = 0.10
    min_novelty_share: float = 0.10
    allow_signed: bool = True
    force_independent_on_stall: bool = True
    portfolio_after: int = 8

    def __post_init__(self) -> None:
        total=float(sum(self.island_budget.values()))
        if total <= 0:
            raise ValueError("island budget must be positive")
        norm={str(k): float(v)/total for k,v in self.island_budget.items()}
        object.__setattr__(self, "island_budget", norm)

    @classmethod
    def default(cls, max_nodes: int = 24) -> "Policy":
        base = cls(
            policy_id="",
            island_budget=dict(DEFAULT_ISLANDS),
            max_nodes=max_nodes,
        )
        return replace(base, policy_id=base.compute_id())

    def compute_id(self) -> str:
        d=self.to_dict(include_id=False)
        payload=json.dumps(d,sort_keys=True,separators=(",",":"))
        return hashlib.sha256(payload.encode()).hexdigest()[:16]

    def to_dict(self, include_id: bool = True) -> dict[str, Any]:
        d=asdict(self)
        d["island_budget"] = dict(self.island_budget)
        if not include_id:
            d.pop("policy_id",None)
        return d

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Policy":
        x=dict(d)
        p=cls(**x)
        if not p.policy_id:
            p=replace(p, policy_id=p.compute_id())
        return p

    def evolved(self, **changes: Any) -> "Policy":
        p=replace(self, **changes, policy_id="")
        return replace(p, policy_id=p.compute_id())


@dataclass(frozen=True)
class ReplayStep:
    launched_node_id: str
    visible_completed_ids: tuple[str, ...]
    observed_gain: float | None
    cost: float


@dataclass(frozen=True)
class ReplayResult:
    policy_id: str
    tree_ids: tuple[str, ...]
    observed_node_ids: tuple[str, ...]
    best_gain: float
    total_cost: float
    auc_best: float
    cost_to_useful: float | None
    tail_loss: float
    novelty_count: int
    duplicate_avoided: int
    trace: tuple[ReplayStep, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
