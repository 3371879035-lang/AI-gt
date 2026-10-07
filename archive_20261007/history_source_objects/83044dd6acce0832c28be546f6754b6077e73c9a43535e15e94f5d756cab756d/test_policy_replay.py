import copy
import importlib.util
from pathlib import Path

import pytest


spec = importlib.util.spec_from_file_location("night_policy_replay", Path(__file__).resolve().parents[1] / "policy_replay.py")
replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)


def node(ident, score, family="attention", parent=None, phase="development", seed=42, minute=0):
    return {"id": ident, "parent_id": parent, "status": "completed", "phase": phase,
        "seed": seed, "created_at": f"2026-09-27T00:{minute:02d}:00+00:00",
        "started_at": f"2026-09-27T00:{minute:02d}:01+00:00",
        "completed_at": f"2026-09-27T00:{minute:02d}:11+00:00", "seconds": 10.,
        "recipe": {"family": family}, "outcome": {"delta_score": score},
        "mean_generalization_gap": 1.0}


def test_negative_progress_is_not_flattened_to_zero():
    records = [node("a", -2), node("b", -.5, family="additive"),
               node("child", -.2, parent="b", family="additive", minute=1)]
    result = replay.replay_history(records)
    group = result["groups"][0]
    assert group["historical_best_signed_delta"] == -.2
    assert group["historical_champion_gain"] == 0
    for run in group["policies"]:
        assert run["best_candidate_delta"] == -.2
        assert run["champion_gain"] == 0
        assert run["signed_auc_delta_seconds"] < 0
        assert run["auc_before_first_completed_observation"] is None
        assert run["completed_order"].index("b") < run["completed_order"].index("child")


@pytest.mark.parametrize("policy", replay.POLICIES)
def test_future_outcome_perturbation_cannot_change_preselection_order(policy):
    records = [node("a", -.4), node("b", -.2), node("c", -.3, family="additive"),
               node("child", -.1, parent="a", minute=1)]
    original = replay.replay_group(records, policy, 40)
    for target in ["a", "b", "c", "child"]:
        altered = copy.deepcopy(records)
        for row in altered:
            if row["id"] == target:
                row["outcome"]["delta_score"] = 10000.
                row["mean_generalization_gap"] = 9000.
        changed = replay.replay_group(altered, policy, 40)
        i = original["selected_order"].index(target)
        assert changed["selected_order"][:i+1] == original["selected_order"][:i+1]


def test_missing_and_cross_evidence_parents_are_not_promoted_to_roots():
    records = [node("a", -.2), node("orphan", 90, parent="missing", minute=1),
               node("different_seed", 80, parent="a", seed=43, minute=1),
               node("child_of_orphan", 100, parent="orphan", minute=2)]
    result = replay.replay_history(records)
    assert result["groups"][0]["nodes"] == 1
    assert {r["id"] for r in result["excluded_records"]} == {"orphan", "different_seed", "child_of_orphan"}


def test_cost_is_revealed_after_choice_and_unfinished_job_has_no_reward():
    record = node("expensive", 99.)
    result = replay.replay_group([record], "baseline_order", cost_budget=5)
    assert result["selected_order"] == ["expensive"]
    assert result["completed_nodes"] == 0
    assert result["best_candidate_delta"] is None
    assert result["signed_auc_delta_seconds"] is None
    assert result["champion_gain"] == 0
