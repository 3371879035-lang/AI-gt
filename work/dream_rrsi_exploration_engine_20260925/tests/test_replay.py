from engine.schema import DiscoveryNode, DiscoveryTree, Policy
from engine.replay import replay, replay_pool


def test_replay_never_reads_unknown_outcome():
    tree = DiscoveryTree("t", (
        DiscoveryNode.simple("root", status="completed", score_gain=0.0, launched_at=0, completed_at=1),
        DiscoveryNode.simple("u", parents=("root",), status="unknown", score_gain=None, launched_at=2, completed_at=None),
    ))
    r = replay(tree, Policy.default(), seed=7)
    assert "u" not in r.observed_node_ids


def test_future_completion_is_not_visible_at_launch():
    tree = DiscoveryTree("t", (
        DiscoveryNode.simple("a", status="completed", score_gain=0.01, launched_at=0, completed_at=10),
        DiscoveryNode.simple("b", status="completed", score_gain=0.02, launched_at=5, completed_at=6),
    ))
    r = replay(tree, Policy.default(max_nodes=2), seed=7)
    assert r.trace[0].visible_completed_ids == ()


def test_replay_cost_equals_all_realized_nodes_traversed():
    tree = DiscoveryTree.chain([("a",1.5,0.01),("b",2.5,0.02)])
    r = replay(tree, Policy.default(max_nodes=2), seed=0)
    assert r.total_cost == 4.0


def test_replay_pool_aggregates_multiple_trees():
    t1=DiscoveryTree.chain([("a",1.0,0.01)])
    t2=DiscoveryTree("t2", (DiscoveryNode.simple("b",status="completed",score_gain=0.03,launched_at=0,completed_at=.5,cost=2.0),))
    r=replay_pool((t1,t2),Policy.default(max_nodes=2),seed=2)
    assert set(r.tree_ids)=={"chain","t2"}
    assert r.best_gain==0.03
    assert r.total_cost==3.0


def test_epsilon_changes_equal_epoch_selection_but_is_seed_deterministic():
    tree=DiscoveryTree('eps',(
        DiscoveryNode.simple('ag',status='completed',score_gain=0.01,launched_at=0,completed_at=1,cost=1,recipe={'id':'ag'},risk_lane='aggressive',family='a'),
        DiscoveryNode.simple('co',status='completed',score_gain=0.02,launched_at=0,completed_at=1,cost=1,recipe={'id':'co'},risk_lane='conservative',family='c'),
    ))
    base=Policy.default(max_nodes=1)
    greedy=base.evolved(epsilon=0.0,island_budget={**base.island_budget,'aggressive':0.7,'conservative':0.01})
    exploratory=greedy.evolved(epsilon=1.0)
    assert replay(tree,greedy,seed=4).observed_node_ids == ('ag',)
    a=replay(tree,exploratory,seed=0).observed_node_ids
    b=replay(tree,exploratory,seed=0).observed_node_ids
    assert a == b
    assert a != ('ag',)
