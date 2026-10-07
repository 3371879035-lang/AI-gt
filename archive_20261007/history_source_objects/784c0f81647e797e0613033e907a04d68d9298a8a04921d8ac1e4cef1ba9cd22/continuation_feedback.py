"""Read-only, hash-checked FIT A/B feedback for the admitted NAS continuation.

This code reads JSON and hashes binary files without deserializing tensors. It
does not import a model, use a GPU, choose a checkpoint, or launch training.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import hashlib
import json
import platform
import statistics

ROOT = Path(__file__).resolve().parents[1]
SEGMENT = "continuation/search500_to2000_v1"


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def bounded(base, relative):
    path = (base / relative).resolve()
    assert path.is_relative_to(base.resolve()), "Own NAS directory only"
    return path


def locate(mirror, relative):
    # Scientific output normally resides in a byte-exact downloaded mirror;
    # original immutable source/contract files reside at ROOT. Both are bound
    # by their recorded SHA before use; never look outside this task root.
    mirrored = bounded(mirror, relative)
    return mirrored if mirrored.is_file() else bounded(ROOT, relative)


def verify(mirror, binding):
    assert set(binding) == {"path", "sha256"}
    path = locate(mirror, binding["path"])
    assert path.is_file() and sha(path) == binding["sha256"], ("SHA mismatch", binding["path"])
    return path


def ref(path):
    return {"path": str(path), "sha256": sha(path)}


def split_summary(split):
    forbidden = {"ids", "A_ids", "B_ids", "A_indices", "B_indices"}
    result = {k: v for k, v in split.items() if k not in forbidden}
    for role in ("A", "B"):
        if role + "_ids" in split:
            result[role + "_rows"] = len(split[role + "_ids"])
    return result


def average(rows, key):
    return statistics.fmean(float(r[key]) for r in rows) if rows else None


def event_block(events, first, last):
    part = [e for e in events if first <= e["step"] <= last]
    arch = [e["alpha_event"] for e in part if e["alpha_event"]["performed"]]
    return {
        "first_step": first, "last_step": last, "actual_W_updates": len(part),
        "mean_A_minibatch_risk_A_units": average(part, "A_MAE_FIT_units"),
        "mean_B_minibatch_risk_A_units": average(arch, "B_MAE_FIT_units"),
        "actual_B_gradient_calls": len(arch),
        "actual_alpha_updates": sum(e["applied"] for e in arch),
        "mean_alpha_gradient_norm": average(arch, "alpha_gradient_norm"),
        "max_alpha_gradient_norm": max((e["alpha_gradient_norm"] for e in arch), default=None),
        "mean_W_gradient_norm_before_clip": average(part, "W_gradient_norm_before_clip"),
        "max_W_gradient_norm_before_clip": max((e["W_gradient_norm_before_clip"] for e in part), default=None),
        "clip5_active_events": sum(e["W_gradient_norm_before_clip"] > 5 for e in part),
    }


def check_counts(counts, step, arm):
    assert counts == {
        "W_updates": step,
        "alpha_updates": step - 50 if arm == "L" else 0,
        "B_gradient_evaluations": step - 50,
        "A_row_exposures": step * 128,
        "B_row_exposures": (step - 50) * 128,
        "weight_backward_calls": step,
        "architecture_gradient_calls": step - 50,
    }, "Full trajectory counters, not merely appended rows"


def audit_row(mirror, point, audited, legacy=False):
    assert audited["step"] == point["step"]
    assert all(audited[k] is True for k in (
        "saved_decode_exact", "all_model_optimizer_RNG_restore_exact", "all_state_unchanged", "metrics_exact"))
    for role in ("checkpoint", "A_prediction", "B_prediction"):
        verify(mirror, point[role])
        if role == "checkpoint" or not legacy:
            assert audited[role + "_sha256"] == point[role]["sha256"]
        else:
            # The original search audit schema records checkpoint hashes only;
            # LEGAL_FEEDBACK already verified the original A/B saved decoder and
            # artifact hashes before this continuation was admitted.
            assert audited.get("saved_decode_exact") is True
    return {k: point[k] for k in ("name", "step", "A", "B", "counts", "diagnostics", "checkpoint")}


def arm_feedback(mirror, arm):
    folder = f"{SEGMENT}/{arm}"
    paths = {name: locate(mirror, f"{folder}/{name}") for name in (
        "CONTRACT.json", "COMPLETED.json", "AUDIT_COMPLETED.json", "EVENTS.jsonl")}
    missing = [str(p) for p in paths.values() if not p.is_file()]
    if missing:
        return {"status": "PENDING_INDEPENDENT_CONTINUATION_AUDIT", "arm": arm, "missing": missing}
    c, report, audit = (read(paths[n]) for n in ("CONTRACT.json", "COMPLETED.json", "AUDIT_COMPLETED.json"))
    assert c["schema"] == "NAS_search_continuation_contract_v1" and c["arm"] == arm
    assert c["from_step"] == 500 and c["to_step"] == 2000
    assert c["checkpoints"] == [750, 1000, 1250, 1500, 1750, 2000]
    assert c["output_dir"] == folder and c["preserve_original_recipe_optimizer_and_RNG"] is True
    assert sha(locate(mirror, "continuation_source/continue_search.py")) == c["controller_sha256"]
    for key in ("parent_freeze", "parent_checkpoint", "parent_audit", "parent_completed", "actor_decision"):
        verify(mirror, c[key])
    parent = read(verify(mirror, c["parent_freeze"]))
    assert parent["source_sha256"] == c["parent_source_sha256"]
    for name, digest in parent["source_sha256"].items():
        assert Path(name).name == name and sha(locate(mirror, f"source/{name}")) == digest
    assert set(parent["packet_sha256"]) == {"FIT.pt"}
    assert sha(locate(mirror, "packets/FIT.pt")) == parent["packet_sha256"]["FIT.pt"]
    assert sha(locate(mirror, "PROPOSAL.json")) == parent["proposal_sha256"]
    assert sha(locate(mirror, "DEADLINE_AND_REFLECTION.json")) == parent["policy_sha256"]
    decision = read(verify(mirror, c["actor_decision"]))
    choices = [x for x in decision.get("continuations", [decision]) if x["arm"] == arm]
    assert len(choices) == 1
    choice = choices[0]
    assert choice["action"] == "CONTINUE_EXACT_STATE" and choice["from_step"] == 500 and choice["to_step"] == 2000
    assert choice["checkpoints"] == c["checkpoints"] and choice["parent_checkpoint"] == c["parent_checkpoint"]
    origin_report = read(verify(mirror, c["parent_completed"]))
    origin_audit = read(verify(mirror, c["parent_audit"]))
    assert origin_audit["pass"] is True and origin_audit["completed_report_sha256"] == c["parent_completed"]["sha256"]
    assert origin_audit["freeze_sha256"] == origin_report["freeze_sha256"] == c["parent_freeze"]["sha256"]
    origin = next(p for p in origin_report["evaluations"] if p["step"] == 500)
    origin_audited = next(p for p in origin_audit["rows"] if p["step"] == 500)
    assert origin["checkpoint"] == c["parent_checkpoint"]
    origin_curve = audit_row(mirror, origin, origin_audited, legacy=True)
    assert report["status"] == "COMPLETED" and report["kind"] == "search_continuation" and report["arm"] == arm
    assert report["contract_sha256"] == audit["contract_sha256"] == sha(paths["CONTRACT.json"])
    assert report["controller_sha256"] == audit["controller_sha256"] == c["controller_sha256"]
    assert report["parent_freeze_sha256"] == audit["parent_freeze_sha256"] == c["parent_freeze"]["sha256"]
    assert report["parent_checkpoint"] == c["parent_checkpoint"]
    assert report["from_step"] == 500 and report["to_step"] == report["total_completed_updates"] == 2000
    assert report["science_updates"] == 1500
    assert audit["pass"] is True and audit["completed_report_sha256"] == sha(paths["COMPLETED.json"])
    assert audit["scientific_retraining_updates"] == 0 and audit["events_hash_exact"] is True
    for receipt in (report, audit, origin_report, origin_audit):
        assert receipt["query_features_read"] is False and receipt["query_truth_present"] is False
    assert [p["step"] for p in report["evaluations"]] == [p["step"] for p in audit["rows"]] == c["checkpoints"]
    assert sha(paths["EVENTS.jsonl"]) == report["events_sha256"]
    events = [json.loads(line) for line in paths["EVENTS.jsonl"].read_text(encoding="utf-8").splitlines()]
    assert [e["step"] for e in events] == list(range(501, 2001))
    assert [e["extra_updates"] for e in events] == list(range(1, 1501))
    for e in events:
        ae = e["alpha_event"]
        assert ae["performed"] is True and ae["applied"] is (arm == "L")
        assert ae["W_and_moments_and_statistics_unchanged"] is True
        assert e["alpha_and_moments_and_statistics_unchanged_by_W"] is True
    curves = [origin_curve]
    for point, row in zip(report["evaluations"], audit["rows"]):
        assert point["extra_updates"] == point["step"] - 500 and point["saved_prediction_state_unchanged"] is True
        curves.append(audit_row(mirror, point, row))
    for curve in curves:
        check_counts(curve["counts"], curve["step"], arm)
        curve["B_is_independent_validation"] = False
        curve["B_minus_A_WMAPE"] = {k: curve["B"][k] - curve["A"][k] for k in ("wmape_iron", "wmape_time")}
    check_counts(report["counts"], 2000, arm)
    steps = [500] + c["checkpoints"]
    return {
        "status": "COMPLETE_INDEPENDENT_CONTINUATION_AUDIT", "arm": arm,
        "evidence": {name: ref(path) for name, path in paths.items()},
        "parent_checkpoint": c["parent_checkpoint"], "parent_state_digest": report["parent_state_digest"],
        "parent_freeze": c["parent_freeze"], "actor_decision": c["actor_decision"],
        "contract": c, "source_split": split_summary(origin["split"]),
        "curves": curves,
        "event_blocks": [event_block(events, a + 1, b) for a, b in zip(steps, steps[1:])],
        "counts": report["counts"], "actual_seconds": report["seconds"],
        "actual_additional_updates": 1500, "total_updates": 2000,
        "audit_scope": audit["scope"],
        "per_edge_gradient_norms": "Not recorded; aggregate alpha and W gradient norms only.",
    }


def pt_feedback(mirror, arm):
    # Optional independent source is deliberately outside frozen nas source.
    relative = f"research_actor/continuation_pt/{arm}/COMPLETED.json"
    path = locate(mirror, relative)
    if not path.is_file():
        return {"status": "PENDING_READ_ONLY_CONTINUATION_PT", "arm": arm, "expected_path": relative}
    probe = read(path)
    assert probe.get("schema") == "audited_GPU_FIT_B_continuation_PT_v1"
    assert probe.get("pass") is True and probe.get("arm") == arm
    assert probe.get("scientific_updates") == 0
    assert probe.get("query_features_read") is False and probe.get("query_truth_present") is False
    assert probe.get("hard_training_admitted") is False
    records = probe.get("records", [])
    assert [r.get("step") for r in records] == [1000, 1500, 2000]
    assert all(r.get("saved_B_decode_exact") is True and r.get("all_computational_state_unchanged") is True and r.get("new_training_updates") == 0 for r in records)
    return {"status": "COMPLETE_READ_ONLY_CONTINUATION_PT", "arm": arm,
            "evidence": ref(path), "schema": probe["schema"],
            "records": [{"step": r["step"], "graph": r["graph"],
                         "ranking_margins": r["ranking_margins"],
                         "B": r["B"], "measured_B": r["measured_B"],
                         "B_metric_abs_errors": r["B_metric_abs_errors"]} for r in records],
            "adjacent_graph_changes": probe["adjacent_graph_changes"],
            "limits": probe["limits"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mirror", default=str(ROOT / "remote_results"))
    ap.add_argument("--output", default="research_actor/CONTINUATION_FEEDBACK.json")
    args = ap.parse_args()
    mirror = Path(args.mirror).resolve()
    assert mirror.is_relative_to(ROOT.resolve()), "Only own NAS root/mirror"
    arms = {arm: arm_feedback(mirror, arm) for arm in ("L", "U")}
    ready = all(v["status"] == "COMPLETE_INDEPENDENT_CONTINUATION_AUDIT" for v in arms.values())
    paired = []
    if ready:
        assert arms["L"]["source_split"] == arms["U"]["source_split"]
        for left, right in zip(arms["L"]["curves"], arms["U"]["curves"]):
            assert left["step"] == right["step"]
            paired.append({"step": left["step"], "L_minus_U_A": {k: left["A"][k] - right["A"][k] for k in left["A"]},
                           "L_minus_U_B": {k: left["B"][k] - right["B"][k] for k in left["B"]},
                           "counts_L": left["counts"], "counts_U": right["counts"]})
    pt = {arm: pt_feedback(mirror, arm) for arm in ("L", "U")}
    pt_ready = all(v["status"] == "COMPLETE_READ_ONLY_CONTINUATION_PT" for v in pt.values())
    package = {
        "schema": "FIT_only_NAS_continuation_actor_feedback_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "READY_FOR_SECOND_ACTOR_DECISION" if ready and pt_ready else "CURVES_READY_PT_PENDING" if ready else "PENDING_ACTUAL_AUDITED_RESULTS",
        "source": ref(Path(__file__)), "arms": arms, "same_step_L_vs_U": paired,
        "PT_measurements": pt, "all_curves_audited": ready, "all_PT_measurements_complete": pt_ready,
        "decision_made": False, "next_action": None, "predicted_gain": None,
        "query_features_loaded": False, "query_truth_loaded": False, "tensor_deserialization": False,
        "training_or_gpu_launched": False,
        "execution_host": {"system": platform.system(), "node": platform.node()},
        "artifact_verification_scope": "SHA-verified on this execution host only; current host recorded explicitly.",
        "complete_local_delivery_verified": False,
        "limits": ["B is reused architecture selection data, not independent validation.",
                   "The 2000 update boundary is administrative, not a learned stop.",
                   "Saved-state audits are not full trajectory replay.",
                   "Only original FIT A/B risks and read-only graph deletion evidence may drive this actor decision.",
                   "A future hard graph's own-inner score must not feed back to select its NAS checkpoint."]}
    output = bounded(ROOT, args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(package, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": package["status"], "path": str(output), "sha256": sha(output)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
