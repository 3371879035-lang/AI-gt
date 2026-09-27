"""Pure scheduling contracts. These fixtures never launch training."""
import copy
import importlib.util
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest


@pytest.fixture
def c():
    path = Path(__file__).with_name("policy.py")
    if not path.exists():
        pytest.fail("The v2 policy implementation is missing")
    spec = importlib.util.spec_from_file_location("tested_policy_v2", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CONTEXT = dict(baseline="Product", split="dev0", seed=1,
               metric="joint_wmape_score_v1", evidence_group="fixture")


def stamp(seconds):
    return (datetime(2026, 9, 27, tzinfo=timezone.utc) + timedelta(seconds=seconds)).isoformat()


def proposal(ident, at=30, parent=None, family="a", operation="add local residual path"):
    return dict(id=ident, family=family, component=ident, parent_id=parent,
                based_on=[parent] if parent else [], created_at=stamp(at),
                split_role="development", uses_confirmation=False, context=copy.deepcopy(CONTEXT),
                hypothesis="A residual path addresses measured residual concentration",
                falsifier="The matched control has equal or smaller held-out error",
                operations=[operation], new_component=False, consecutive_mechanism_failures=0)


def observed(ident, at=0, parent=None, family="a", delta=-1, operation="add local residual path"):
    return dict(**proposal(ident, at, parent, family, operation), status="completed",
                completed_at=stamp(at + 2), delta=delta, gap=.1, seconds=2.)


def test_negative_lineage_gets_one_evidence_justified_child(c):
    history = [observed("bad", delta=-10), observed("good", family="b", delta=.3)]
    negative = proposal("negative_child", parent="bad", operation="add direct linear skip")
    positive = proposal("positive_child", parent="good", family="b")
    result = c.rank_proposals([positive, negative], history, {"stall_patience": 1}, 1)
    assert result["selected"] == ["negative_child"]
    assert result["critic_receipts"]["negative_child"]["derived_stall"] == 1
    assert result["critic_receipts"]["negative_child"]["protection_reason"] == "first_evidence_justified_child"


def test_same_family_other_root_is_not_suppressed(c):
    history = [observed("failed", delta=-100)]
    result = c.rank_proposals([proposal("different_mechanism")], history, {"stall_patience": 1}, 1)
    assert result["selected"] == ["different_mechanism"]
    assert result["critic_receipts"]["different_mechanism"]["derived_stall"] == 0


def test_first_trials_reserve_different_lineages(c):
    result = c.rank_proposals([proposal("b"), proposal("a", family="b")], [],
                             {"protected_novel_slots": 2}, 2)
    assert result["selected"] == ["a", "b"]
    assert result["protected"] == ["a", "b"]


def test_declarations_cannot_reset_measured_stall(c):
    history = [observed("root", delta=-1), observed("child", at=4, parent="root", delta=-2)]
    pending = proposal("grandchild", parent="child", operation="increase epochs")
    pending.update(new_component=True, consecutive_mechanism_failures=0)
    result = c.rank_proposals([pending], history, {"stall_patience": 2}, 1)
    assert result["selected"] == []
    assert result["critic_receipts"]["grandchild"]["derived_stall"] == 2
    assert result["critic_receipts"]["grandchild"]["reason"] == "lineage_stalled"


def test_signed_parent_improvement_resets_stall_below_baseline(c):
    history = [observed("root", delta=-3), observed("child", at=4, parent="root", delta=-2)]
    result = c.rank_proposals([proposal("next", parent="child")], history, {"stall_patience": 1}, 1)
    assert result["selected"] == ["next"]
    assert result["critic_receipts"]["next"]["derived_stall"] == 0


def test_control_progress_uses_actual_completed_control_delta(c):
    control = observed("control", delta=-3)
    candidate = observed("candidate", delta=-2)
    candidate["mechanism_control"] = "control"
    result = c.rank_proposals([proposal("next", parent="candidate")], [control, candidate], {}, 1)
    assert result["critic_receipts"]["next"]["parent_progress"] == 1


@pytest.mark.parametrize("change", [
    {"status": "running"}, {"split_role": "confirmation"}, {"official_score": 99},
    {"uses_confirmation": True}, {"test_labels_used": True}, {"completed_at": stamp(40)},
    {"context": {**CONTEXT, "seed": 2}},
])
def test_ineligible_history_cannot_enter_ranking(c, change):
    row = observed("old")
    row.update(change)
    with pytest.raises(ValueError):
        c.rank_proposals([proposal("new")], [row], {}, 1)


def test_claimed_parent_must_have_been_completed_when_child_created(c):
    with pytest.raises(ValueError):
        c.rank_proposals([proposal("new", at=1, parent="old")], [observed("old")], {"as_of": stamp(40)}, 1)


def test_ordered_closure_preserves_priority_and_shared_dependencies_once(c):
    jobs = {"reference": {"kind": "reference"}, "shared": {"mechanism_control": "shared"},
            "z": {"mechanism_control": "shared", "required_job_ids": ["reference"]},
            "a": {"mechanism_control": "shared"}, "excluded": {}}
    assert c.ordered_job_closure(jobs, ["z", "a"], ["reference"]) == ["reference", "shared", "z", "a"]
    assert c.ordered_job_closure(jobs, ["a"]) == ["shared", "a"]


def test_dependency_cycle_rejected(c):
    with pytest.raises(ValueError):
        c.ordered_job_closure({"a": {"required_job_ids": ["b"]}, "b": {"required_job_ids": ["a"]}}, ["a"])


def chain():
    return [observed("root", delta=-1),
            observed("child", at=4, parent="root", delta=-2, operation="add direct linear skip"),
            observed("grandchild", at=8, parent="child", delta=-3, operation="increase epochs")]


def test_stall_patience_changes_replay_trajectory(c):
    strict = c.replay(chain(), {"stall_patience": 2}, 30)
    patient = c.replay(chain(), {"stall_patience": 3}, 30)
    assert [r["id"] for r in strict["trace"]] == ["root", "child"]
    assert [r["id"] for r in patient["trace"]] == ["root", "child", "grandchild"]
    assert strict["gain_auc"] == patient["gain_auc"] == 0
    assert strict["retained_gain"] == patient["retained_gain"] == 0


def test_replay_bundle_costs_are_deduplicated(c):
    nodes = [observed("one", delta=.1), observed("two", at=4, family="b", delta=.2)]
    nodes[0]["candidate_job_ids"], nodes[1]["candidate_job_ids"] = ["one"], ["two"]
    jobs = {"base": {"kind": "reference", "seconds": 2},
            "control": {"seconds": 3, "mechanism_control": "control"},
            "one": {"seconds": 5, "mechanism_control": "control"},
            "two": {"seconds": 7, "mechanism_control": "control"}}
    result = c.replay(nodes, {}, 17, jobs=jobs)
    assert result["seconds"] == 17
    assert result["completed"] == 2
    assert result["trace"][0]["job_ids"] == ["base", "control", "one"]
    assert result["trace"][1]["job_ids"] == ["two"]


def test_pending_bundle_never_releases_candidate_outcome(c):
    row = observed("one", delta=123)
    row["candidate_job_ids"] = ["one"]
    jobs = {"control": {"seconds": 9, "mechanism_control": "control"},
            "one": {"seconds": 2, "mechanism_control": "control"}}
    result = c.replay([row], {}, 10, jobs=jobs)
    assert result["retained_gain"] == 0
    assert result["signed_best"] is None
    assert result["completed"] == 0
    assert result["trace"][0]["released_delta"] is None
    assert result["trace"][0]["status"] == "budget_exhausted"


def test_future_rewards_costs_and_flags_do_not_change_first_choice(c):
    rows = [observed("a", delta=-1), observed("b", family="b", delta=1)]
    first = c.replay(rows, {}, 30)["trace"][0]["id"]
    rows[1].update(delta=10000, seconds=.001, consecutive_mechanism_failures=100, new_component=True)
    assert c.replay(rows, {}, 30)["trace"][0]["id"] == first == "a"


def test_replay_does_not_select_future_proposal_before_created(c):
    early, later = observed("z", at=0), observed("a", at=100, family="b")
    result = c.replay([later, early], {}, 10)
    assert [row["id"] for row in result["trace"]] == ["z", "a"]
    assert result["trace"][1]["selection_at"] == stamp(100)


def test_replay_missing_parent_and_noncausal_parent_rejected(c):
    with pytest.raises(ValueError):
        c.replay([observed("orphan", parent="absent")], {}, 30)
    with pytest.raises(ValueError):
        c.replay([observed("root", at=3), observed("child", at=4, parent="root")], {}, 30)


@pytest.mark.parametrize("change", [{"official_score": 99}, {"split_role": "confirmation"},
                                   {"confirmation_used": True}, {"status": "pending"}])
def test_replay_forbids_non_development_rewards(c, change):
    row = observed("one")
    row.update(change)
    with pytest.raises(ValueError):
        c.replay([row], {}, 30)


def test_missing_audit_is_unavailable_and_all_negative_tie_keeps_base(c):
    result = c.compare_policies(chain(), [{"id": "base", "stall_patience": 3},
                                         {"id": "strict", "stall_patience": 2}], budgets=(30,))
    assert result["chosen"]["id"] == "base"
    assert result["comparisons"][0]["audit_gain_auc"] is None
    assert result["utility_improved"] is False


def test_audit_outcome_cannot_choose_policy(c):
    audit = observed("audit", delta=-9)
    audit["context"]["split"] = "dev2"
    policies = [{"id": "base"}, {"id": "strict", "stall_patience": 1}]
    first = c.compare_policies(chain() + [audit], policies, budgets=(30,))["chosen"]
    audit["delta"] = 1e8
    assert c.compare_policies(chain() + [audit], policies, budgets=(30,))["chosen"] == first


def test_initial_completed_history_preserves_incumbent_and_paid_bundle(c):
    old, new = observed("old", delta=.5), observed("new", at=4, parent="old", delta=-1)
    old["candidate_job_ids"], new["candidate_job_ids"] = ["old"], ["new"]
    jobs = {"base": {"kind": "reference", "seconds": 1},
            "shared": {"seconds": 3, "mechanism_control": "shared"},
            "old": {"seconds": 2, "mechanism_control": "shared"},
            "new": {"seconds": 2, "mechanism_control": "shared"}}
    result = c.replay([new], {}, 3, jobs=jobs, initial_history=[old])
    assert result["trace"][0]["job_ids"] == ["new"]
    assert result["seconds"] == 2
    assert result["completed"] == 1
    assert result["retained_gain"] == result["gain_auc"] == .5


def test_real_job_outcomes_preserve_multi_primary_and_parent_alias(c):
    root = proposal("root_proposal", at=0)
    root["candidate_job_ids"] = ["root_job"]
    child = proposal("child_proposal", at=10, parent="root_job", operation="add direct linear skip")
    child["candidate_job_ids"] = ["child_job", "shuffled_job"]
    outcomes = [observed("root_job", delta=-2), observed("root_control", delta=-3),
                observed("child_job", at=10, parent="root_job", delta=-1),
                observed("shuffled_job", at=10, parent="root_job", delta=-1.5)]
    outcomes[0]["mechanism_control"] = "root_control"
    jobs = {"root_control": {"seconds": 2, "mechanism_control": "root_control"},
            "root_job": {"seconds": 2, "mechanism_control": "root_control"},
            "child_job": {"seconds": 2, "mechanism_control": "shuffled_job"},
            "shuffled_job": {"seconds": 2, "mechanism_control": "shuffled_job"}}
    result = c.replay([root, child], {}, 20, jobs=jobs, outcomes=outcomes)
    assert [row["id"] for row in result["trace"]] == ["root_proposal", "child_proposal"]
    assert result["trace"][1]["released_outcomes"] == {"child_job": -1, "shuffled_job": -1.5}
    assert result["trace"][1]["released_delta"] is None
    assert result["trace"][0]["research_progress"] == 1
    assert result["signed_best"] == -1
    assert result["retained_gain"] == 0
    assert result["completed"] == 2
    assert result["seconds"] == 8


def test_multi_primary_pending_bundle_hides_all_outcomes(c):
    p = proposal("bundle", at=0)
    p["candidate_job_ids"] = ["a", "b"]
    rows = [observed("a", delta=.5), observed("b", delta=.8)]
    jobs = {"a": {"seconds": 2}, "b": {"seconds": 3}}
    result = c.replay([p], {}, 3, jobs=jobs, outcomes=rows)
    assert result["trace"][0]["released_outcomes"] == {}
    assert result["retained_gain"] == 0
