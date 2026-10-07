"""Close the immutable incremental296 cut, without changing any training state."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    ap = ROOT / "readonly_review/INCREMENTAL_CHECKPOINT_AUDIT_20261002T225340144168Z.json"
    prior = ROOT / "ROOT_CURVE_REVIEW_0628.json"
    pp = ROOT / "POLICY_CAUSAL_REVIEW.json"
    audit, old_review, policy = read(ap), read(prior), read(pp)
    assert audit["passed"] and audit["cutoff_completed_points"] == 296
    assert audit["new_completed_points_audited"] == audit["new_adjacent_parentlinks_exact"] == 153
    assert sha(audit["state_cutoff_path"]) == audit["state_cutoff_sha256"] == policy["STATE_sha256"]
    assert policy["actual_completed_points_at_cut"] == 296
    registry = read(ROOT / "reviewed_jobs.json")
    assert registry["reviewed_cutoff_points"] == len(registry["reviewed"]) == 143
    previous_registry_sha = sha(ROOT / "reviewed_jobs.json")
    trajectories = old_review["trajectories"]
    new_rows = audit["new_RESULT_metric_path_hash_index"]
    seen = {x["segment"] for x in registry["reviewed"]}
    for row in new_rows:
        assert row["segment"] not in seen
        seen.add(row["segment"])
        rp, mp = Path(row["RESULT_path"]), Path(row["INNER_METRIC_path"])
        assert sha(rp) == row["RESULT_sha256"] and sha(mp) == row["INNER_METRIC_sha256"]
        result, metric = read(rp), read(mp)
        cp = rp.with_name("CURVES.json")
        assert sha(cp) == result["curves_sha256"] == row["artifact_hashes"]["CURVES.json"]
        curve = read(cp)[-1]
        assert curve["step"] == result["completed_steps"] == row["completed_steps"]
        key = "|".join((result["fold"], result["config"]["origin"], result["config"]["risk"]))
        strong = metric["strongest_registered_own_inner_control"]
        trajectories[key].append(dict(
            step=curve["step"], FIT_score=curve["training"]["score"], inner_score=metric["metrics"]["score"],
            strong_score=strong["metrics"]["score"], delta_strong=metric["metrics"]["score"]-strong["metrics"]["score"],
            effective_support=curve["inference_effective_support"], key_SD=curve["wholeFIT_key_SD"],
            key_RMS=curve["wholeFIT_key_RMS"], FIT_episode_MAE=curve["FIT_episode_MAE"],
            FIT_episode_RNC=curve["FIT_episode_RNC"], floor_fraction=curve["floor_fraction"],
            actual_parameter_sha256=curve["actual_parameter_sha256"], RESULT_sha256=row["RESULT_sha256"],
            INNER_METRIC_sha256=row["INNER_METRIC_sha256"]))
    for points in trajectories.values():
        points.sort(key=lambda x: x["step"])
        assert len({x["step"] for x in points}) == len(points)
    assert sum(map(len, trajectories.values())) == len(seen) == 296
    matched = []
    for fold in ("dev0", "dev1", "dev2"):
        for origin in ("time", "absolute_time", "dual"):
            left = {v["step"]: v for v in trajectories[f"{fold}|{origin}|literal_mae"]}
            right = {v["step"]: v for v in trajectories[f"{fold}|{origin}|rnc"]}
            matched.extend(dict(fold=fold, origin=origin, step=s,
                RNC_minus_literal_MAE=right[s]["inner_score"]-left[s]["inner_score"])
                for s in sorted(left.keys() & right.keys()))
    selected = [{k: c[k] for k in ("job", "fold", "risk", "origin", "selected_steps", "selected_metrics",
        "selected_minus_strong", "observed_latest_steps", "latest_minus_selected", "actual_strong_kind")}
        for c in policy["chains"]]
    time_rnc_delta = [c["selected_minus_strong"] for c in selected if c["origin"] == "time" and c["risk"] == "rnc"]
    review = dict(schema="root_actual_completed_curves_incremental_fixed_cut_v2", private=True,
        captured_utc=datetime.now(timezone.utc).isoformat(), cutoff_points=296, new_points_closed=153,
        prior_points_not_reaudited=143, prior_root_review_sha256=sha(prior), previous_registry_sha256=previous_registry_sha,
        independent_incremental_audit_path=str(ap), independent_incremental_audit_sha256=sha(ap),
        state_cutoff_sha256=audit["state_cutoff_sha256"], policy_causal_review_sha256=sha(pp),
        trajectories=trajectories, actual_same_step_matched_risks=matched, selected_actual_sources=selected,
        RNC_Time_selected_mean_delta_strong=sum(time_rnc_delta)/3,
        interpretation=[
            "Real RNC geometry and literal-value functions continue to move. At the completed latest points, Time effective support is40.6-43.8, absolute-Time25.6-26.7, dual2.8-4.4; growing key norms accompany the concentration. This association does not prove that scale causes the validation errors.",
            "RNC Time FIT score reaches about98.03-98.05 while own-inner remains95.82-96.05, below the strong96.13-96.32 parents. Its selected0/640/640 gives a negative three-fold mean; step0 is an untrained weighted residual, not new representation gain.",
            "Independent absolute-Time RNC is better than matched literal-MAE at the same later steps on dev0/dev1, but dev2 is mixed and all selected independent predictions are far below their strong actual parents. Dual results also remain materially below the strong parents.",
            "The finite controller genuinely uses source-bound observed feedback:297 dispatches,296 metric feedbacks and297 feedback-model updates replay exactly at this cut.109 uncertain continuations include28 confident declines from the incumbent whose adjacent intervals still cross zero. This is the frozen AND rule, not evidence of recent improvement or full Dream-RSI policy learning.",
            "Four chains stopped on negative paired evidence and13 at the administrative32768 cap; one chain remains active at this immutable cut. The cap is not proof of sufficient training or a whole-family impossibility. Do not restart completed chains or change their frozen recipe.",
            "The current evidence points to a FIT-versus-own-inner gap and decoder/geometry limitations worth a tightly matched diagnostic; it does not establish a GPU bottleneck, noise floor, hidden target intervals, or a specific remedy."
        ], optimizer_updates=0, saved_forward_recomputations=0, full_training_trajectory_rebuilds=0,
        metric_truth_reopened=False, outer_or689_opened=False, development_folds_reused=True,
        row_bootstrap_is_independent_training_variance=False, noise_floor_calibrated=False,
        phase_scientific_review_completed=False, new_candidate_qualified=False, official_score_claimed=False)
    target = ROOT / "ROOT_CURVE_REVIEW_0700.json"
    save(target, review)
    registry["reviewed"].extend(new_rows)
    registry.update(root_scientific_review_completed=False, reviewed_cutoff_points=296,
        independent_audit_path=str(ap), independent_audit_sha256=sha(ap),
        root_curve_review_path=str(target), root_curve_review_sha256=sha(target),
        reason="Immutable296 cut closed incrementally; active/aftercut outputs excluded; no strong gain or qualified candidate.")
    save(ROOT / "reviewed_jobs.json", registry)
    print(json.dumps(dict(passed=True, root_closed_points=296, new_points=153, root_review_sha256=sha(target),
        RNC_Time_selected_mean_delta_strong=review["RNC_Time_selected_mean_delta_strong"],
        phase_scientific_review_completed=False, new_candidate_qualified=False), ensure_ascii=False))


if __name__ == "__main__":
    main()
