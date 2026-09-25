from pathlib import Path
import json
from engine.import_history import normalize_partial_node, build_bootstrap_pool


def test_partial_history_never_fabricates_parent_or_launch_order():
    n = normalize_partial_node({"candidate":"X","gain":0.003})
    assert n.history_quality == "historical_partial"
    assert n.parent_node_ids == ()
    assert n.launched_at is None


def test_unknown_historical_proposal_remains_unknown():
    n = normalize_partial_node({"candidate":"X","executed":False})
    assert n.status == "unknown"
    assert n.score_gain is None


def test_bootstrap_pool_preserves_unknowns(tmp_path):
    cfg={"trees":[{"tree_id":"x","history_quality":"historical_partial","nodes":[
        {"candidate":"done","gain":0.01,"executed":True,"family":"svr"},
        {"candidate":"u","executed":False,"family":"gp"}
    ]}]}
    p=tmp_path/'history.json'; p.write_text(json.dumps(cfg))
    trees=build_bootstrap_pool(p)
    assert len(trees)==1
    assert trees[0].nodes[1].status=='unknown'


def test_save_pool_creates_parent_directory(tmp_path):
    from engine.schema import DiscoveryTree
    from engine.import_history import save_pool
    out = tmp_path / 'nested' / 'results' / 'pool.json'
    save_pool((DiscoveryTree.chain([('a', 1.0, 0.01)]),), out)
    assert out.exists()
