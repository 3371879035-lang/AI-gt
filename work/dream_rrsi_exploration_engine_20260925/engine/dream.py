from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Iterable
import random
from .schema import Policy, DiscoveryTree, ReplayResult
from .history import History, edit_budget
from .replay import replay_pool


@dataclass(frozen=True)
class DreamCandidate:
    policy: Policy
    replay: ReplayResult
    objective: float

    def to_dict(self):
        return {"policy": self.policy.to_dict(), "replay": self.replay.to_dict(), "objective": self.objective}


@dataclass(frozen=True)
class DreamReport:
    incumbent_policy_id: str
    winner_policy_id: str
    candidates: tuple[DreamCandidate,...]
    simulator_tree_count: int
    partial_tree_count: int
    limitations: tuple[str,...] = ()

    def to_dict(self):
        return {
            "incumbent_policy_id":self.incumbent_policy_id,
            "winner_policy_id":self.winner_policy_id,
            "simulator_tree_count":self.simulator_tree_count,
            "partial_tree_count":self.partial_tree_count,
            "limitations":list(self.limitations),
            "candidates":[c.to_dict() for c in self.candidates],
        }


def _renorm_with_floors(b: dict[str,float], min_aggressive: float, min_novelty: float) -> dict[str,float]:
    b={k:max(0.0,float(v)) for k,v in b.items()}
    b.setdefault('aggressive',0.0); b.setdefault('independent_origin',0.0)
    b['aggressive']=max(b['aggressive'],min_aggressive)
    b['independent_origin']=max(b['independent_origin'],min_novelty)
    total=sum(b.values())
    if total<=1.0:
        b['portfolio']=b.get('portfolio',0.0)+(1.0-total)
        return b
    floors={'aggressive':min_aggressive,'independent_origin':min_novelty}
    fixed=sum(floors.values())
    excess={k:max(0.0,v-floors.get(k,0.0)) for k,v in b.items()}
    ex=sum(excess.values())
    target=max(0.0,1.0-fixed)
    scale=target/ex if ex>0 else 0.0
    out={k:floors.get(k,0.0)+excess[k]*scale for k in b}
    return out


def mutate_policy(policy: Policy, history: History, seed: int, count: int) -> tuple[Policy,...]:
    rng=random.Random(seed)
    stalled=history.is_stalled()
    max_edit_radius=edit_budget(round_index=len(history.records), stalled=stalled)
    parent_rules=['ucb','uniform','novelty','recent_yield']
    out=[]; seen={policy.policy_id}
    attempts=0
    while len(out)<count and attempts<count*50+50:
        attempts+=1
        b=dict(policy.island_budget)
        keys=list(b)
        k=rng.choice(keys)
        delta=rng.uniform(-0.10,0.16 if stalled else 0.10)
        b[k]=max(0.01,b[k]+delta)
        if stalled and policy.force_independent_on_stall and rng.random()<0.65:
            b['independent_origin']=b.get('independent_origin',0.0)+rng.uniform(0.05,0.18)
            b['symbolic']=b.get('symbolic',0.0)+rng.uniform(0.0,0.08)
        b=_renorm_with_floors(b,policy.min_high_risk_share,policy.min_novelty_share)
        changes={
            'island_budget':b,
            'parent_rule':rng.choice(parent_rules) if rng.random()<0.35 else policy.parent_rule,
            'epsilon':min(1.0,max(0.0,policy.epsilon+rng.uniform(-0.15,0.20))),
            'ucb_bonus':max(0.0,policy.ucb_bonus*rng.choice([0.5,1.0,2.0])),
            'novelty_weight':max(0.0,policy.novelty_weight+rng.uniform(-0.1,0.25)),
            'edit_radius':min(max_edit_radius,max(1,policy.edit_radius+rng.choice([-1,0,1,2] if stalled else [-1,0,1]))),
            'max_nodes':min(128,max(4,policy.max_nodes+rng.choice([-8,-4,0,4,8,16]))),
            'stall_patience':min(12,max(2,policy.stall_patience+rng.choice([-1,0,1]))),
            'portfolio_after':min(64,max(1,policy.portfolio_after+rng.choice([-4,-2,0,2,4]))),
        }
        p=policy.evolved(**changes)
        if p.policy_id not in seen:
            seen.add(p.policy_id); out.append(p)
    return tuple(out)


def replay_objective(r: ReplayResult) -> float:
    useful_cost=r.cost_to_useful if r.cost_to_useful is not None else r.total_cost+5.0
    return (
        120.0*r.best_gain
        + 8.0*r.auc_best/max(1,len(r.observed_node_ids))
        + 0.02*r.novelty_count
        - 0.015*useful_cost
        + 4.0*min(0.0,r.tail_loss)
        + 0.002*r.duplicate_avoided
    )


def dream(pool: tuple[DiscoveryTree,...] | list[DiscoveryTree], incumbent_policy: Policy, history: History, seed: int, count: int) -> DreamReport:
    policies=[incumbent_policy]
    policies.extend(mutate_policy(incumbent_policy,history,seed,count=max(0,count-1)))
    candidates=[]
    for i,p in enumerate(policies):
        rr=replay_pool(tuple(pool),p,seed=seed+i*7919)
        candidates.append(DreamCandidate(p,rr,replay_objective(rr)))
    candidates.sort(key=lambda c:(c.objective, c.policy.policy_id==incumbent_policy.policy_id, c.policy.policy_id),reverse=True)
    partial=sum(1 for t in pool if t.history_quality=='historical_partial')
    limitations=[]
    if pool and partial==len(pool):
        limitations.append('policy ranking is underidentified because all simulator trees are historical_partial and missing launch chronology is not fabricated')
    elif partial:
        limitations.append('some simulator trees are historical_partial; replay on those trees preserves recorded order rather than fabricating branch chronology')
    return DreamReport(
        incumbent_policy.policy_id,
        candidates[0].policy.policy_id,
        tuple(candidates),
        len(pool),
        partial,
        tuple(limitations),
    )
