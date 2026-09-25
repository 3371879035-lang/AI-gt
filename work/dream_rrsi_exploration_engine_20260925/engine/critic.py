from __future__ import annotations
from dataclasses import dataclass
from typing import Iterable
from .schema import DiscoveryNode
from .history import History


@dataclass(frozen=True)
class CriticVerdict:
    accepted: bool
    reasons: tuple[str,...] = ()


class Critic:
    def __init__(self, existing_fingerprints: Iterable[str] = (), pruned_components: Iterable[str] = ()):
        self.existing_fingerprints=set(existing_fingerprints)
        self.pruned_components=set(pruned_components)

    def review(self, node: DiscoveryNode, history: History | None = None) -> CriticVerdict:
        reasons=[]
        r=node.recipe
        if bool(r.get("uses_validation_labels")) or bool(r.get("uses_test_labels")) or bool(r.get("uses_leaderboard_labels")):
            reasons.append("label_leakage")
        if bool(r.get("globally_fit_oof_inside_outer_holdout")):
            reasons.append("outer_holdout_leakage")
        if bool(r.get("split_specific_hardcode")):
            reasons.append("split_specific_logic")
        if node.fingerprint in self.existing_fingerprints:
            reasons.append("duplicate")
        if node.proposal_component in self.pruned_components and not bool(r.get("revive_pruned")):
            reasons.append("pruned_component")
        return CriticVerdict(not reasons,tuple(reasons))


@dataclass(frozen=True)
class SelectionRule:
    noise_floor: float = 0.001
    cost_rate: float = 0.0

    def accept(self, incumbent_score: float, candidate_score: float, *, incumbent_cost: float, candidate_cost: float) -> bool:
        gain=float(candidate_score)-float(incumbent_score)
        extra_cost=max(0.0,float(candidate_cost)-float(incumbent_cost))
        required=float(self.noise_floor)+float(self.cost_rate)*extra_cost
        return gain >= required
