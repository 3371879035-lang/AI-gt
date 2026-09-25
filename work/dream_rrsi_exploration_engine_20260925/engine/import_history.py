from __future__ import annotations
from pathlib import Path
from typing import Any, Mapping
import json
from .schema import DiscoveryNode, DiscoveryTree


def normalize_partial_node(raw: Mapping[str, Any]) -> DiscoveryNode:
    executed=bool(raw.get('executed', True))
    gain=raw.get('gain', raw.get('score_gain')) if executed else None
    status='completed' if executed and gain is not None else 'unknown'
    completed_at=raw.get('completed_at') if status!='unknown' else None
    return DiscoveryNode(
        node_id=str(raw.get('node_id', raw.get('candidate','unknown'))),
        parent_node_ids=tuple(raw.get('parent_node_ids', ())),
        round_id=str(raw.get('round_id','historical')),
        proposal_component=str(raw.get('proposal_component', raw.get('component','unknown'))),
        hypothesis=str(raw.get('hypothesis','')),
        recipe=dict(raw.get('recipe', {'family':raw.get('family','unknown'),'candidate':raw.get('candidate','unknown')})),
        risk_lane=str(raw.get('risk_lane','unknown')),
        family=str(raw.get('family','unknown')),
        targets=tuple(raw.get('targets',())),
        split_id=str(raw.get('split_id','historical')),
        cost=float(raw.get('cost',1.0)),
        launched_at=raw.get('launched_at'),
        completed_at=completed_at,
        status=status,
        score_gain=None if gain is None else float(gain),
        worst_gain=raw.get('worst_gain'),
        positive_fraction=raw.get('positive_fraction'),
        solver_warnings=tuple(raw.get('solver_warnings',())),
        history_quality='historical_partial',
        artifact_refs=tuple(raw.get('artifact_refs',())),
    )


def import_report(path: str | Path) -> DiscoveryTree:
    p=Path(path)
    data=json.loads(p.read_text())
    q=data if 'nodes' in data else {'tree_id':p.stem,'history_quality':'historical_partial','nodes':data.get('results',[])}
    nodes=tuple(normalize_partial_node(n) for n in q['nodes'])
    return DiscoveryTree(str(q.get('tree_id',p.stem)),nodes,str(q.get('history_quality','historical_partial')))


def build_bootstrap_pool(source: str | Path) -> tuple[DiscoveryTree,...]:
    p=Path(source)
    if p.is_dir():
        p=p/'config'/'history_sources.json'
    data=json.loads(p.read_text())
    trees=[]
    for t in data.get('trees',[]):
        nodes=tuple(normalize_partial_node(n) for n in t.get('nodes',[]))
        trees.append(DiscoveryTree(str(t['tree_id']),nodes,str(t.get('history_quality','historical_partial'))))
    return tuple(trees)


def save_pool(trees: tuple[DiscoveryTree,...], path: str | Path) -> None:
    p=Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({'trees':[t.to_dict() for t in trees]},indent=2,sort_keys=True))


def load_pool(path: str | Path) -> tuple[DiscoveryTree,...]:
    data=json.loads(Path(path).read_text())
    return tuple(DiscoveryTree.from_dict(t) for t in data.get("trees",[]))
