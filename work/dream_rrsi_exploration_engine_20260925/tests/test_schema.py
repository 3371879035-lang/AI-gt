from dataclasses import FrozenInstanceError
import pytest
from engine.schema import DiscoveryNode, Policy, recipe_fingerprint


def test_discovery_node_is_immutable():
    node = DiscoveryNode(
        node_id="n1", parent_node_ids=(), round_id="r1",
        proposal_component="time", hypothesis="h",
        recipe={"alpha": 1, "note": "ignored metadata"},
        risk_lane="aggressive", family="svr", targets=("time",),
        split_id="s1", cost=2.0, launched_at=1.0, completed_at=2.0,
        status="completed", score_gain=0.01,
    )
    with pytest.raises(FrozenInstanceError):
        node.status = "unknown"


def test_recipe_fingerprint_ignores_cosmetic_metadata():
    a = {"family":"svr","C":3.0,"note":"x","lineage":"A"}
    b = {"family":"svr","C":3.0,"note":"y","lineage":"B"}
    assert recipe_fingerprint(a) == recipe_fingerprint(b)
    assert recipe_fingerprint({"family":"svr","C":4.0}) != recipe_fingerprint(a)


def test_policy_round_trip_is_exact():
    p = Policy.default()
    assert Policy.from_dict(p.to_dict()) == p
