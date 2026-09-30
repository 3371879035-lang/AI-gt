"""Meaningful evidence-boundary tests; no training or competition data needed."""
import copy
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / "policy.py"
spec = importlib.util.spec_from_file_location("overnight_policy", SOURCE)
policy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(policy)


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / "results").mkdir()
        (self.root / "curves").mkdir()
        (self.root / "curves" / "curve.json").write_text("[]", encoding="utf-8")

    def tearDown(self):
        self.temp.cleanup()

    def event(self, experiment="e1", seed=101, split="f0", **changes):
        out = {
            "experiment_id": experiment, "parent_id": "baseline", "family": "attention_pc",
            "proposal": "conditional token residual", "hypothesis": "identity-preserving representation helps",
            "structural_edit": {"representation": "named tokens"},
            "source_hash": "a" * 64, "protocol_hash": "b" * 64, "parent_recipe_hash": "c" * 64,
            "seed": seed, "split": split, "expected_splits": ["f0", "f1", "f2"],
            "status": "completed", "protocol_valid": True,
            "metrics": {"metric_name": "wmape_time", "direction": "lower", "unit": "fraction",
                        "train": .03, "select": .035, "test": .036, "parent_test": .037},
            "curves_path": "curves/curve.json", "compute_cost": {"wall_seconds": 2.0},
            "claims_scope": "historical_local_development", "experiment_order": 0,
            "observed_history_ids": [],
        }
        out.update(changes)
        return out

    def save(self, event, name=None):
        path = self.root / "results" / (name or f"{event['experiment_id']}_{event['seed']}_{event['split']}.json")
        path.write_text(json.dumps(event), encoding="utf-8")

    def candidate(self, experiment="e1", seed=101, **changes):
        for split in ("f0", "f1", "f2"):
            self.save(self.event(experiment, seed, split, **changes))

    def feedback(self):
        return policy.build_feedback(self.root)

    def test_missing_or_truthy_protocol_not_valid(self):
        for value in (None, False, 1, "true"):
            event = self.event(protocol_valid=value)
            self.assertIn("protocol_not_explicitly_valid", policy.validate_event(event))
        event = self.event()
        del event["protocol_valid"]
        self.assertIn("missing:protocol_valid", policy.validate_event(event))

    def test_proposals_never_imported(self):
        (self.root / "proposals").mkdir()
        (self.root / "proposals" / "future.json").write_text(json.dumps(self.event()), encoding="utf-8")
        self.assertEqual(self.feedback()["eligible_fold_runs"], 0)

    def test_duplicate_run_is_not_extra_seed_or_fold(self):
        self.candidate()
        self.save(self.event(), "archive_copy.json")
        feedback = self.feedback()
        self.assertEqual(feedback["eligible_fold_runs"], 3)
        self.assertEqual(len(feedback["duplicate_records"]), 1)
        self.assertEqual(feedback["completed_candidates"][0]["complete_seed_count"], 1)

    def test_conflicting_duplicate_is_excluded_not_cherry_picked(self):
        self.candidate()
        event = self.event()
        event["metrics"]["test"] = .001
        self.save(event, "misleading_better_copy.json")
        feedback = self.feedback()
        self.assertEqual(len(feedback["completed_candidates"]), 0)
        self.assertEqual(feedback["partial_candidates"][0]["missing_splits"], ["f0"])
        self.assertIn("conflicting_duplicate_run_identity", feedback["excluded_records"][0]["reasons"])

    def test_partial_fold_does_not_become_experiment(self):
        self.save(self.event())
        feedback = self.feedback()
        self.assertEqual(feedback["completed_candidates"], [])
        self.assertEqual(feedback["family_feedback"], [])
        self.assertEqual(len(feedback["partial_candidates"]), 1)

    def test_parent_or_unit_difference_creates_separate_context(self):
        self.candidate("a")
        self.candidate("b", parent_recipe_hash="different_parent")
        metric = copy.deepcopy(self.event()["metrics"])
        metric["unit"] = "score_points"
        self.candidate("c", metrics=metric)
        feedback = self.feedback()
        self.assertEqual(len(feedback["policy_replay"]), 3)
        with self.assertRaises(ValueError):
            policy.replay(feedback["completed_candidates"], policy.POLICIES["exploit"])

    def test_official_fields_are_not_selection_signal(self):
        self.candidate(official_score=99.999)
        result = self.feedback()["completed_candidates"][0]
        self.assertAlmostEqual(result["mean_fold_gain"], .001)
        self.assertNotIn("official_score", json.dumps(result))

    def test_seed_variation_not_counted_as_independent_folds(self):
        self.candidate(seed=101)
        metric = copy.deepcopy(self.event()["metrics"])
        metric["test"] = .038
        self.candidate(seed=102, metrics=metric)
        result = self.feedback()["completed_candidates"][0]
        self.assertEqual(result["complete_seed_count"], 2)
        self.assertAlmostEqual(result["mean_fold_gain"], 0)
        self.assertGreater(result["seed_gain_sd"], 0)
        self.assertFalse(result["all_seeds_positive"])

    def test_invalid_experiments_do_not_create_stall(self):
        self.candidate("valid")
        self.candidate("broken1", protocol_valid=False, experiment_order=1)
        self.candidate("broken2", protocol_valid=False, experiment_order=2)
        feedback = self.feedback()
        self.assertEqual(feedback["family_feedback"][0]["consecutive_nonpositive_edits"], 0)
        self.assertFalse(any(r["type"] == "mechanism_pivot" for r in feedback["codex_research_requests"]))

    def test_replay_does_not_peek_at_candidate_outcome(self):
        metric = copy.deepcopy(self.event()["metrics"])
        metric["test"] = .04
        self.candidate("first_negative", metrics=metric, experiment_order=0)
        metric["test"] = .001
        self.candidate("later_amazing", metrics=metric, experiment_order=1)
        nodes = self.feedback()["completed_candidates"]
        replay = policy.replay(nodes, policy.POLICIES["exploit"], 6)
        self.assertEqual(replay["trace"][0]["experiment_id"], "first_negative")
        self.assertLess(replay["best_observed_signed_gain"], 0)

    def test_replay_respects_observation_dependencies(self):
        self.candidate("ancestor", family="t2", experiment_order=0)
        self.candidate("attention_child", observed_history_ids=["ancestor"], experiment_order=1)
        replay = policy.replay(self.feedback()["completed_candidates"], policy.POLICIES["protected_structure"])
        self.assertEqual([t["experiment_id"] for t in replay["trace"]], ["ancestor", "attention_child"])

    def test_unknown_prerequisite_not_fabricated(self):
        self.candidate(observed_history_ids=["unobserved_experiment"])
        replay = policy.replay(self.feedback()["completed_candidates"], policy.POLICIES["exploit"])
        self.assertEqual(replay["trace"], [])
        self.assertIsNone(replay["new_branch_forecast"])

    def test_verified_external_context_prerequisite_is_warm_start_only(self):
        self.candidate('earlier',experiment_order=0,parent_id='other_parent',parent_recipe_hash='d'*64)
        self.candidate('child',experiment_order=1,observed_history_ids=['earlier'])
        f=self.feedback()
        context=next(c['context_id'] for c in f['completed_candidates'] if c['experiment_id']=='child')
        replay=f['policy_replay'][context]['exploit']
        self.assertEqual([t['experiment_id'] for t in replay['trace']],['child'])
        self.assertEqual(replay['verified_external_warm_start_ids'],['earlier'])
        self.assertEqual(replay['consumed_work_seconds'],6.)
        self.assertAlmostEqual(replay['best_observed_signed_gain'],.001)
        # Invalid external history must not unblock a child.
        self.candidate('earlier',experiment_order=0,parent_id='other_parent',parent_recipe_hash='d'*64,protocol_valid=False)
        f=self.feedback()
        self.assertEqual(f['policy_replay'][context]['exploit']['trace'],[])

    def test_missing_observation_history_blocks_replay_not_metrics(self):
        for split in ("f0", "f1", "f2"):
            event = self.event(split=split)
            del event["observed_history_ids"]
            self.save(event)
        nodes = self.feedback()["completed_candidates"]
        self.assertEqual(len(nodes), 1)
        self.assertEqual(policy.replay(nodes, policy.POLICIES["exploit"])["status"], "evidence_insufficient")

    def test_nonfinite_or_missing_curves_are_ineligible(self):
        event = self.event()
        event["metrics"]["test"] = float("nan")
        self.assertIn("nonfinite_or_missing_metric:test", policy.validate_event(event))
        event = self.event(curves_path="curves/not_created.json")
        self.assertIn("curves_file_missing", policy.validate_event(event, self.root))

    def test_two_negative_complete_seeds_justify_pivot(self):
        metric = copy.deepcopy(self.event()["metrics"])
        metric["test"] = .0371
        self.candidate(seed=101, metrics=metric)
        self.candidate(seed=102, metrics=metric)
        requests = self.feedback()["codex_research_requests"]
        self.assertTrue(any(r["type"] == "valid_nonpositive_mechanism_pivot" for r in requests))

    def test_protected_attention_not_eliminated_by_bad_history(self):
        metric = copy.deepcopy(self.event()["metrics"])
        metric["test"] = .05
        self.candidate("attention_bad", metrics=metric, experiment_order=0)
        self.candidate("attention_new", metrics=metric, experiment_order=1)
        self.candidate("t2", family="t2", experiment_order=2)
        feedback = self.feedback()
        state = next(x for x in feedback["family_feedback"] if x["family"] == "attention_pc")
        self.assertEqual(state["consecutive_nonpositive_edits"], 2)
        self.assertTrue(state["protected_exploration_eligible"])
        replay = policy.replay(feedback["completed_candidates"], policy.POLICIES["protected_structure"], 6)
        self.assertEqual(replay["trace"][0]["experiment_id"], "attention_bad")

    def test_atomic_feedback_is_valid_json(self):
        self.candidate()
        policy.write_feedback(self.root)
        saved = json.loads((self.root / "feedback.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["schema_version"], policy.VERSION)
        self.assertFalse(saved["official_scores_used_for_selection"])

    def test_fold_observation_metadata_conflict_not_replayable(self):
        self.candidate()
        self.save(self.event(split="f1", observed_history_ids=["different_visible_result"]))
        feedback = self.feedback()
        self.assertEqual(feedback["completed_candidates"], [])
        self.assertEqual(feedback["partial_candidates"][0]["reason"], "fold_metadata_conflict")

    def test_nan_extra_field_cannot_crash_ingestion(self):
        self.candidate(unused_extra=float("nan"))
        feedback = self.feedback()
        self.assertEqual(feedback["completed_candidates"], [])
        self.assertEqual(len(feedback["excluded_records"]), 3)


if __name__ == "__main__":
    unittest.main()
