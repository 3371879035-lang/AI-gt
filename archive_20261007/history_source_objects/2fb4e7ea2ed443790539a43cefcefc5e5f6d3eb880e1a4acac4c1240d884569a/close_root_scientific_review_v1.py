"""Close the fully consumed finite batch, without training or changing runtime."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

BASE = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


review_path = BASE / "reviews/ROOT_LIVE_SNAPSHOT_000166_REVIEW.json"
review = load(review_path)
closed_path = BASE / "live_runtime_v3/events/000168__controller_batch_closed.json"
closed = load(closed_path)
assert closed["active_workers"] == 0 and closed["valid_completed_feedback_receipts"] == 16
assert not closed["simulation_only"]
assert review["valid_completed_segment_count"] == 16
assert review["reviewed_updates_only"] == closed["reserved_updates"] == 102000
assert len(review["actual_native_launches"]) == 16
control_path = BASE.parent / "matched_controls_v2/ROOT_COLD_T2_FOUNDATION_REVIEW.json"
control = load(control_path)
controls = {x["scope"]: x for x in control["rows"]}
curves = {}
for segment in review["scalar_curve_reviews"]:
    curves.setdefault(segment["chain"], []).extend(segment["curve"])
comparisons = []
for chain, points in sorted(curves.items()):
    points.sort(key=lambda x: x["step"])
    assert len({x["step"] for x in points}) == len(points)
    scope = chain.split("_inner_", 1)[0] + "_inner"
    parent = controls[scope]
    best = max(points, key=lambda p: p["own_inner_score"])
    comparisons.append({"chain": chain, "scope": scope,
                        "points": points, "descriptive_best_completed_step": best["step"],
                        "best_own_inner_score": best["own_inner_score"],
                        "minus_actual_sameFIT_cold_T2_score": best["own_inner_score"] - parent["T2_local_score"],
                        "best_time_wmape_minus_actual_sameFIT_cold_T2": best["own_inner_wmape_iron_time"][1] - parent["T2_WMAPE_time"],
                        "terminal_minus_best": points[-1]["own_inner_score"] - best["own_inner_score"],
                        "terminal_FIT_minus_inner": points[-1]["FIT_minus_inner_score"]})
mini = [x for x in comparisons if x["chain"].endswith("tabm_mini_deepen")]
assert len(mini) == 3 and all(x["descriptive_best_completed_step"] == 2000 for x in mini)
report = {
    "schema": "root_model_dream_finite_batch_closed_scientific_review_v1",
    "reviewed_at_utc": datetime.now(timezone.utc).isoformat(),
    "status": "complete_saved_audited_root_closed_no_promotion",
    "source_freeze_sha256": review["source_freeze_sha256"],
    "root_complete_snapshot_review": {"path": str(review_path), "sha256": digest(review_path)},
    "controller_closed_event": {"path": str(closed_path), "sha256": digest(closed_path)},
    "sameFIT_cold_T2_control_review": {"path": str(control_path), "sha256": digest(control_path)},
    "actual_cold_chains": 9, "actual_complete_segments": 16,
    "actual_research_AdamW_updates": 102000, "actual_research_backward_calls": 102000,
    "actual_saved_checkpoint_audits": sum(len(x["curve"]) for x in review["scalar_curve_reviews"]),
    "saved_audit_optimizer_updates": 0, "root_review_optimizer_updates": 0,
    "whole_training_trajectory_reconstruction_claimed": False,
    "all_dual_target_metrics_independently_recomputed_locally": True,
    "active_frozen_source_unchanged": True,
    "actual_terminal_state_resumes": review["actual_terminal_state_resumes"],
    "actual_feedback_policy_stops": 6, "administrative_cap_chains": 3,
    "policy_scientific_gain_demonstrated": False,
    "nine_chain_curve_and_matched_control_comparisons": comparisons,
    "Mini_common_completed_2000_score_mean": sum(x["best_own_inner_score"] for x in mini) / 3,
    "Mini_common_completed_2000_minus_cold_T2_mean": sum(x["minus_actual_sameFIT_cold_T2_score"] for x in mini) / 3,
    "interpretation": [
        "All nine best completed new scores remain below the actual same-FIT cold T2 foundation.",
        "For the literal full-support NCA pairs, FIT improves through6000 while inner falls after500; late training does not rescue this recipe.",
        "SNS improves the matched full-support NCA best local score in each fold but still remains below cold T2. Support exposure and computation differ.",
        "Mini has its best joint checkpoint at2000 in every fold. Later retained terminal states keep fitting FIT while inner gains do not transfer.",
        "These curves establish a gap for these frozen recipes, not a universal failure of neural methods or proof of a noise floor.",
        "The current best official96.5136 was supplied by the human for E235; no new model is proven to reach96.52.",
        "The human authorized one separate diagnostic submission despite no matched-parent gain. This is an exception for diagnostic export, not promotion.",
        "A Time-only new-model package with unchanged lawful Iron can test official-vs-local direction; one feedback cannot identify a unique root cause.",
        "Official receipt may compare real submissions and guide direction; no hidden-label inference, per-row supervision, checkpoint or mix tuning from feedback."
    ],
    "diagnostic_candidate_proposed_not_yet_exported": "unchanged dual-Mini recipe fullFIT2000, export Time-only with lawful fixed Iron",
    "qualified_new_score_improvements": 0, "new_submission_zip": False,
    "official_score_claimed": False, "strong_W07_C063_sameFIT_control_rebuilt": False,
    "independent_training_noise_calibrated": False,
    "development_inner_reuse_and_adaptive_selection_bias": True,
    "normal_complete_controller_restart": False,
    "next_mechanism_requires_independent_model_source_proposal_and_root_gate": True
}
output = BASE / "reviews/ROOT_MODEL_DREAM_BATCH_CLOSED.json"
assert not output.exists()
output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps({"path": str(output), "sha256": digest(output), "updates": 102000,
                  "saved_points": report["actual_saved_checkpoint_audits"],
                  "Mini_best_mean": report["Mini_common_completed_2000_score_mean"],
                  "Mini_minus_cold_T2_mean": report["Mini_common_completed_2000_minus_cold_T2_mean"]}, ensure_ascii=False))
