from engine.critic import Critic, SelectionRule
from engine.schema import DiscoveryNode
from engine.history import History, EditRecord


def test_critic_rejects_validation_label_leakage():
    n = DiscoveryNode.simple("x", recipe={"uses_validation_labels": True})
    assert Critic().review(n).accepted is False


def test_critic_does_not_reject_distance_from_incumbent():
    n = DiscoveryNode.simple("x", recipe={"prediction_distance": 999.0})
    assert Critic().review(n).accepted is True


def test_noise_floor_blocks_tiny_gain():
    rule = SelectionRule(noise_floor=0.002, cost_rate=0.0)
    assert rule.accept(0.0, 0.001, incumbent_cost=1.0, candidate_cost=1.0) is False


def test_duplicate_recipe_is_rejected():
    h=History()
    h.append(EditRecord(0,("time",),"h","abc",.01,1.0,True))
    n=DiscoveryNode.simple("x",recipe={"family":"svr"})
    verdict=Critic(existing_fingerprints={n.fingerprint}).review(n,h)
    assert verdict.accepted is False
    assert "duplicate" in verdict.reasons


def test_pruned_component_can_be_revived_explicitly():
    c=Critic(pruned_components={"symbolic"})
    n=DiscoveryNode.simple("x",proposal_component="symbolic",recipe={"revive_pruned":True})
    assert c.review(n).accepted is True
