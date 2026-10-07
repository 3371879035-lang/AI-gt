"""Incrementally close only the already audited final three checkpoints."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json

ROOT = Path(__file__).resolve().parent
read = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save(p, v):
    Path(p).write_text(json.dumps(v, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")


def main():
    ap = ROOT / "readonly_review/TERMINAL_TAIL_AUDIT_20261002T230225304578Z.json"
    audit = read(ap)
    assert audit["passed"] and audit["total_completed_points"] == 299 and audit["new_completed_points"] == 3
    assert sha(audit["state_cutoff_path"]) == audit["state_cutoff_sha256"]
    prior = ROOT / "ROOT_CURVE_REVIEW_0700.json"
    review, registry = read(prior), read(ROOT / "reviewed_jobs.json")
    assert registry["reviewed_cutoff_points"] == len(registry["reviewed"]) == review["cutoff_points"] == 296
    old_registry_sha = sha(ROOT / "reviewed_jobs.json")
    tail = audit["new_RESULT_metric_path_hash_index"]
    trajectories = review["trajectories"]
    seen = {x["segment"] for x in registry["reviewed"]}
    for row in tail:
        assert row["segment"] not in seen
        seen.add(row["segment"])
        rp, mp = Path(row["RESULT_path"]), Path(row["INNER_METRIC_path"])
        assert sha(rp) == row["RESULT_sha256"] and sha(mp) == row["INNER_METRIC_sha256"]
        r, m = read(rp), read(mp)
        cp = rp.with_name("CURVES.json")
        assert sha(cp) == r["curves_sha256"]
        c = read(cp)[-1]
        assert c["step"] == r["completed_steps"] == row["completed_steps"]
        key = "|".join((r["fold"], r["config"]["origin"], r["config"]["risk"]))
        strong = m["strongest_registered_own_inner_control"]
        trajectories[key].append(dict(step=c["step"], FIT_score=c["training"]["score"], inner_score=m["metrics"]["score"],
            strong_score=strong["metrics"]["score"], delta_strong=m["metrics"]["score"]-strong["metrics"]["score"],
            effective_support=c["inference_effective_support"], key_SD=c["wholeFIT_key_SD"], key_RMS=c["wholeFIT_key_RMS"],
            FIT_episode_MAE=c["FIT_episode_MAE"], FIT_episode_RNC=c["FIT_episode_RNC"], floor_fraction=c["floor_fraction"],
            actual_parameter_sha256=c["actual_parameter_sha256"], RESULT_sha256=row["RESULT_sha256"], INNER_METRIC_sha256=row["INNER_METRIC_sha256"]))
    assert sum(map(len, trajectories.values())) == len(seen) == 299
    for v in trajectories.values():
        v.sort(key=lambda x: x["step"])
    selected, endpoints = [], []
    for key, points in sorted(trajectories.items()):
        best = max(points, key=lambda x: x["inner_score"])
        selected.append(dict(chain=key, step=best["step"], delta_strong=best["delta_strong"], inner_score=best["inner_score"]))
        endpoints.append(dict(chain=key, step=points[-1]["step"], FIT_score=points[-1]["FIT_score"],
            inner_score=points[-1]["inner_score"], delta_strong=points[-1]["delta_strong"],
            effective_support=points[-1]["effective_support"]))
    completion = read(ROOT / "COMPLETED.json")
    assert completion["completed_segments"] == 299 and completion["counts"] == {"stop": 18}
    session = read(ROOT / "SESSION.json")
    for name, expected in session["sources"].items():
        assert sha(ROOT / "snapshot" / name) == expected
    native = read(ROOT / "NATIVE_LAUNCH_RECEIPT.json")
    assert native["identity"] == read(ROOT / "DRIVER.json")
    review.update(schema="root_finite_rank_geometry_terminal_review_v1", captured_utc=datetime.now(timezone.utc).isoformat(),
        cutoff_points=299, total_chains=18, experimental_configs=6, newly_closed_terminal_points=3,
        prior296_root_review_sha256=sha(prior), previous_registry_sha256=old_registry_sha,
        terminal_tail_audit_sha256=sha(ap), terminal_state_sha256=audit["state_cutoff_sha256"],
        COMPLETED_sha256=sha(ROOT / "COMPLETED.json"), NATIVE_LAUNCH_RECEIPT_sha256=sha(ROOT / "NATIVE_LAUNCH_RECEIPT.json"),
        selected_terminal_sources=selected, actual_endpoint_summary=endpoints,
        sum_actual_completed_FIT_optimizer_updates=sum(v[-1]["step"] for v in trajectories.values()),
        root_phase_scientific_review_completed=True, phase_scientific_review_completed=True,
        final_tail_interpretation="The final literal-MAE Time dev1 trajectory reaches32768:FIT97.90817 versus own-inner95.76882, deltaStrong-.49817. Its selected initial checkpoint remains unchanged. Final299 points are18 stateful chains, not299 independent models. No strong new candidate, blind refit, export or official score is produced.",
        future_direction="Only three fixed raw-Time RNC selected geometries may receive a separately gated local-response diagnostic. Historical V11 already contains this solver; do not claim a new algorithm or remap bad old parameters. Prototype/tiny checks are being prepared; official-data jobs are not launched.",
        normal_driver_completed_not_restarted=True, frozen_source_hashes_exact=True,
        training_budgets_not_sufficiency_proof=True, private=True)
    target = ROOT / "ROOT_TERMINAL_REVIEW_0705.json"
    save(target, review)
    registry["reviewed"].extend(tail)
    registry.update(root_scientific_review_completed=True, reviewed_cutoff_points=299,
        terminal_independent_audit_path=str(ap), terminal_independent_audit_sha256=sha(ap),
        root_curve_review_path=str(target), root_curve_review_sha256=sha(target),
        reason="All299 actual completed checkpoints closed incrementally; finite driver normally ended; no new strong candidate or ZIP.")
    save(ROOT / "reviewed_jobs.json", registry)
    print(json.dumps(dict(passed=True, root_closed_terminal_points=299, new_tail=3, root_review_sha256=sha(target),
        actual_FIT_optimizer_updates=review["sum_actual_completed_FIT_optimizer_updates"], new_candidate=False), ensure_ascii=False))


if __name__ == "__main__":
    main()
