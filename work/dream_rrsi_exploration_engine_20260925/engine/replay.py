from __future__ import annotations
import math, random
from .schema import DiscoveryNode, DiscoveryTree, Policy, ReplayResult, ReplayStep


def _completed_nodes(tree: DiscoveryTree) -> list[DiscoveryNode]:
    return [n for n in tree.nodes if n.status != "unknown" and n.score_gain is not None]


def _visible_before(nodes: list[DiscoveryNode], launch_time: float | None, exclude: str) -> tuple[str,...]:
    if launch_time is None:
        return ()
    ids=[]
    for n in nodes:
        if n.node_id == exclude or n.completed_at is None:
            continue
        if n.completed_at <= launch_time:
            ids.append(n.node_id)
    return tuple(sorted(ids))


def _priority(node: DiscoveryNode, policy: Policy, visible: list[DiscoveryNode], rng: random.Random) -> tuple:
    lane_share=float(policy.island_budget.get(node.risk_lane, 0.0))
    novelty=1.0 if node.family and all(v.family != node.family for v in visible) else 0.0
    parent_gain=max((v.score_gain or 0.0 for v in visible if v.node_id in node.parent_node_ids), default=0.0)
    jitter=rng.random()*1e-9
    if policy.parent_rule == "uniform":
        return (jitter,)
    if policy.parent_rule == "novelty":
        return (novelty*policy.novelty_weight + lane_share, parent_gain, jitter)
    if policy.parent_rule == "recent_yield":
        return (parent_gain, lane_share, novelty, jitter)
    return (parent_gain + policy.ucb_bonus*novelty + lane_share, novelty, jitter)


def replay(tree: DiscoveryTree, policy: Policy, seed: int = 0) -> ReplayResult:
    rng=random.Random(seed)
    nodes=_completed_nodes(tree)
    if not nodes:
        return ReplayResult(policy.policy_id,(tree.tree_id,),(),0.0,0.0,0.0,None,0.0,0,0,())

    remaining=list(nodes)
    observed=[]
    trace=[]
    best=0.0
    auc=0.0
    total_cost=0.0
    cost_to_useful=None
    families=set()
    duplicate_seen=set()
    duplicate_avoided=0

    while remaining and len(observed) < policy.max_nodes:
        min_launch=min((n.launched_at if n.launched_at is not None else math.inf) for n in remaining)
        if math.isinf(min_launch):
            epoch=[remaining[0]]
        else:
            epoch=[n for n in remaining if n.launched_at == min_launch]
        visible=[n for n in nodes if n.node_id in observed]
        if len(epoch) > 1 and rng.random() < policy.epsilon:
            node=rng.choice(epoch)
        else:
            epoch.sort(key=lambda n:_priority(n,policy,visible,rng), reverse=True)
            node=epoch[0]
        remaining.remove(node)

        fp=node.fingerprint
        if fp in duplicate_seen:
            duplicate_avoided+=1
            continue
        duplicate_seen.add(fp)

        visible_ids=_visible_before(nodes,node.launched_at,node.node_id)
        observed.append(node.node_id)
        gain=float(node.score_gain or 0.0)
        total_cost += float(node.cost)
        best=max(best,gain)
        auc += best
        if cost_to_useful is None and gain >= 0.001:
            cost_to_useful=total_cost
        if node.family:
            families.add(node.family)
        trace.append(ReplayStep(node.node_id,visible_ids,gain,float(node.cost)))

    gains=[s.observed_gain or 0.0 for s in trace]
    tail_loss=min(gains) if gains else 0.0
    return ReplayResult(
        policy.policy_id,(tree.tree_id,),tuple(observed),best,total_cost,auc,cost_to_useful,
        tail_loss,len(families),duplicate_avoided,tuple(trace)
    )


def replay_pool(trees: tuple[DiscoveryTree,...] | list[DiscoveryTree], policy: Policy, seed: int = 0) -> ReplayResult:
    results=[replay(t,policy,seed+i*1009) for i,t in enumerate(trees)]
    if not results:
        return ReplayResult(policy.policy_id,(),(),0.0,0.0,0.0,None,0.0,0,0,())
    observed=tuple(x for r in results for x in r.observed_node_ids)
    traces=tuple(x for r in results for x in r.trace)
    total=sum(r.total_cost for r in results)
    ctu=[r.cost_to_useful for r in results if r.cost_to_useful is not None]
    return ReplayResult(
        policy.policy_id,
        tuple(r.tree_ids[0] for r in results),
        observed,
        max(r.best_gain for r in results),
        total,
        sum(r.auc_best for r in results),
        min(ctu) if ctu else None,
        min(r.tail_loss for r in results),
        sum(r.novelty_count for r in results),
        sum(r.duplicate_avoided for r in results),
        traces,
    )
