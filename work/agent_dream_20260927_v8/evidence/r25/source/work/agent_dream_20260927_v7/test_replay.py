"""Safety and causal replay tests; fixtures never run a training worker."""
import copy
import importlib.util
from pathlib import Path
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("v7_replay_tested", HERE / "replay.py")
r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)

CTX = dict(baseline="base", split="dev0", seed=1,
           metric="joint_wmape_score_v1", evidence_group="group")


def fixture():
    proposal = dict(id="request::p", family="new", component="p", parent_id=None,
        based_on=[], created_at="2026-09-27T00:00:00+00:00", split_role="development",
        uses_confirmation=False, context=CTX, hypothesis="new relation", falsifier="no gain",
        operations=["represent cross target relation"], candidate_job_ids=["a", "b"], round_number=12)
    outcomes = [dict(id=k, family="new", component=k, parent_id=None,
        created_at=proposal["created_at"], completed_at="2026-09-27T00:00:10+00:00",
        status="completed", split_role="development", context=CTX, delta=d, gap=0., seconds=2.,
        mechanism_control="control") for k, d in (("a", .2), ("b", -.1), ("control", .05))]
    jobs = {"ref":dict(seconds=3., required_job_ids=[]),
            "control":dict(seconds=2., required_job_ids=["ref"]),
            "a":dict(seconds=2., required_job_ids=["ref"], mechanism_control="control"),
            "b":dict(seconds=2., required_job_ids=["ref"], mechanism_control="control")}
    return dict(context=CTX, proposals=[proposal], outcomes=outcomes, jobs=jobs)


class ReplayTests(unittest.TestCase):
    def test_bundle_preserves_signed_jobs_and_unique_reference_control_costs(self):
        result = r.evaluate_group(fixture(), r.VARIANTS[0], "earlier")
        self.assertEqual(result["run"]["seconds"], 9.)
        entry = result["run"]["trace"][0]
        self.assertEqual(entry["released_outcomes"], {"a": .2, "b": -.1})
        self.assertIsNone(entry["released_delta"])
        self.assertEqual(entry["job_ids"], ["ref", "control", "a", "b"])

    def test_partial_bundle_remains_unknown_not_a_partial_positive_reward(self):
        group = fixture()
        group["outcomes"] = [x for x in group["outcomes"] if x["id"] != "b"]
        group["jobs"]["b"]["seconds"] = None
        group["jobs"]["b"]["observed_elapsed_seconds"] = 1.25
        result = r.evaluate_group(group, r.VARIANTS[0], "earlier")
        self.assertIsNone(result["run"])
        self.assertEqual(result["unknown_proposals"][0]["id"], "request::p")
        self.assertEqual(result["unknown_proposals"][0]["missing_outcome_ids"], ["b"])
        self.assertEqual(result["unknown_proposals"][0]["recorded_elapsed_seconds_by_job"]["b"], 1.25)

    def test_future_parent_is_rejected_not_initialised_as_available(self):
        group = fixture()
        group["proposals"][0]["parent_id"] = "control"
        with self.assertRaisesRegex(ValueError, "causal parent"):
            r.evaluate_group(group, r.VARIANTS[0], "earlier")

    def test_context_mixing_rejected(self):
        group = fixture()
        group["outcomes"][0]["context"] = {**CTX, "seed": 2}
        with self.assertRaisesRegex(ValueError, "context"):
            r.evaluate_group(group, r.VARIANTS[0], "earlier")

    def test_later_results_cannot_change_earlier_selection_and_ties_allow_trial(self):
        comparisons = [dict(policy=p, earlier_gain_auc=0., later_gain_auc=i)
                       for i, p in enumerate(r.VARIANTS)]
        a = r.choose_trial(comparisons)
        comparisons[-1]["later_gain_auc"] = 999.
        self.assertEqual(a, r.choose_trial(comparisons))
        self.assertEqual(a["policy"], r.VARIANTS[1])
        self.assertFalse(a["validated_improvement"])
        self.assertEqual(a["selection_reason"], "predeclared_experimental_trial_after_tie")

    def test_adoption_rejects_tampered_source_and_tampered_policy(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "source.txt"
            path.write_text("original", encoding="utf-8")
            p = copy.deepcopy(r.VARIANTS[1])
            report = dict(schema_version=1, trial_policy=p, policy_sha256=r.v1.fingerprint(p),
                adoption_mode="experimental_trial", validated_improvement=False,
                trial_budget=copy.deepcopy(r.TRIAL_BUDGET),
                provenance=dict(input_sha256={"source.txt":r.v1.digest(path.read_bytes())}))
            self.assertEqual(r.verify_adoption(root, report), p)
            changed = copy.deepcopy(report)
            changed["trial_policy"]["stall_patience"] = 99
            with self.assertRaises(ValueError):
                r.verify_adoption(root, changed)
            path.write_text("changed", encoding="utf-8")
            with self.assertRaises(ValueError):
                r.verify_adoption(root, report)


if __name__ == "__main__":
    unittest.main()
