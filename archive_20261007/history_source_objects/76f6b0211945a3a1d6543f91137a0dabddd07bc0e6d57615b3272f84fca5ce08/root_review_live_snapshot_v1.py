"""Read one immutable live snapshot; write private aggregate root review only."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
RUNTIME = BASE / "live_runtime_v3"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    pointer_path = RUNTIME / "CURRENT_STATE.json"
    pointer = read(pointer_path)
    state_path = Path(pointer["state_path"])
    assert sha(state_path) == pointer["state_sha256"]
    state = read(state_path)
    freeze_path = BASE / "FREEZE_v3.json"
    freeze_sha = sha(freeze_path)
    assert freeze_sha == state["source_freeze_sha256"]
    assert state["simulation_only"] is False
    freeze = read(freeze_path)
    for mapping in (freeze["worker_source_hashes"], freeze["controller_source_hashes"]):
        for name, expected in mapping.items():
            assert sha(BASE / name) == expected, name
    bindings_path = BASE / "METRIC_BINDINGS.json"
    assert sha(bindings_path) == freeze["local_metric_bindings_sha256"]
    bindings = read(bindings_path)["scopes"]

    events = []
    for path in sorted((RUNTIME / "events").glob("*.json")):
        if int(path.name.split("__", 1)[0]) <= pointer["serial"]:
            value = read(path)
            assert value["source_freeze_sha256"] == freeze_sha
            events.append((path, value))
    completion_events = {
        e["aggregate_receipt_sha256"]: (path, e)
        for path, e in events
        if e["event"] == "completed_segment_valid_own_inner_feedback"
    }

    rows = []
    for ref in state["completed_feedback_receipts"]:
        receipt_path = Path(ref["path"])
        assert sha(receipt_path) == ref["sha256"]
        receipt = read(receipt_path)
        assert receipt["execution_valid"] and receipt["own_inner_only"]
        event_path, event = completion_events[ref["sha256"]]
        audit_path = Path(event["saved_state_audit_path"])
        assert sha(audit_path) == event["saved_state_audit_sha256"]
        audit = read(audit_path)
        assert audit["passed"] and audit["query_labels_or_path_sent_to_transport"] is False
        artifacts = audit_path.parent
        result_path = artifacts / "RESULT.json"
        assert sha(result_path) == receipt["worker_receipt_sha256"] == audit["worker_result_sha256"]
        result = read(result_path)
        assert result["status"] == "complete"
        assert result["source_freeze_sha256"] == freeze_sha
        assert result["source_hashes"] == freeze["worker_source_hashes"]
        assert result["query_truth_physically_absent"] and not result["query_metrics_computed"]
        records = {x["step"]: x for x in result["checkpoint_records"]}
        audit_records = {x["step"]: x for x in audit["checkpoints"]}
        prepared = []
        # Validate every saved-state/decoder/NPZ/FIT binding BEFORE local truth.
        for point in receipt["points"]:
            step = point["step"]
            record = records[step]
            checkpoint = artifacts / f"step{step:05d}.pt"
            prediction = artifacts / f"prediction{step:05d}.npz"
            fit_path = artifacts / f"FIT_EVAL{step:05d}.json"
            assert sha(checkpoint) == record["checkpoint_sha256"] == point["checkpoint_sha256"]
            assert sha(prediction) == record["prediction_sha256"]
            assert sha(fit_path) == record["FIT_evaluation_sha256"]
            decoder_ref = audit_records[step]["fresh_decoder_audit"]
            decoder_path = Path(decoder_ref["path"])
            assert sha(decoder_path) == decoder_ref["sha256"]
            decoder = read(decoder_path)
            assert decoder["passed"] and decoder["fresh_decoder_byteexact"]
            assert decoder["FIT_diagnostic_exact"] and decoder["training_state_unchanged"]
            assert decoder["actual_AdamW_updates"] == decoder["actual_backward_calls"] == 0
            assert not decoder["query_truth_read"]
            assert decoder["checkpoint_sha256"] == record["checkpoint_sha256"]
            assert decoder["complete_state_sha256"] == record["complete_state_sha256"]
            prepared.append((point, prediction, read(fit_path)))
        metric_ref = bindings[receipt["scope"]]
        metric_path = Path(metric_ref["path"])
        assert sha(metric_path) == metric_ref["sha256"]
        with np.load(metric_path, allow_pickle=False) as metric:
            ids, truth = metric["query_ids"], metric["query_y"]
            curve = []
            for point, prediction, fit in prepared:
                with np.load(prediction, allow_pickle=False) as saved:
                    assert np.array_equal(ids, saved["query_ids"])
                    pred = saved["prediction"]
                    assert pred.shape == truth.shape == (368, 2)
                    assert np.isfinite(pred).all()
                    wmape = np.abs(pred - truth).sum(axis=0) / np.abs(truth).sum(axis=0)
                score = float(100.0 - 50.0 * wmape.sum())
                assert abs(score - point["score"]) < 1e-12
                assert fit["FIT_local_score"] == point["FIT_local_score"]
                curve.append({"step": point["step"], "own_inner_score": score,
                              "own_inner_wmape_iron_time": wmape.tolist(),
                              "FIT_score": fit["FIT_local_score"],
                              "FIT_wmape_iron_time": fit["FIT_wmape_by_target"],
                              "FIT_minus_inner_score": fit["FIT_local_score"] - score})
        best = max(curve, key=lambda x: x["own_inner_score"])
        terminal = curve[-1]
        rows.append({"chain": receipt["chain"], "scope": receipt["scope"],
                     "receipt_path": str(receipt_path), "receipt_sha256": ref["sha256"],
                     "audit_path": str(audit_path), "audit_sha256": event["saved_state_audit_sha256"],
                     "curve": curve, "best_completed_step": best["step"],
                     "terminal_minus_best_score": terminal["own_inner_score"] - best["own_inner_score"],
                     "segment_updates": result["segment_updates"],
                     "worker_elapsed_seconds": receipt["elapsed_seconds"],
                     "feedback_visible_controller_elapsed_seconds": event["elapsed_seconds"],
                     "receipt_controller_elapsed_seconds_is_pre_audit": receipt["controller_elapsed_seconds"],
                     "feedback_event_path": str(event_path), "feedback_event_sha256": sha(event_path)})

    launches, stops, resumes = [], [], []
    terminal_bindings = {
        (read(Path(r["path"]))["chain"], p["step"]): p
        for r in state["completed_feedback_receipts"]
        for p in read(Path(r["path"]))["points"] if p["segment_terminal"]
    }
    for path, event in events:
        if event["event"] == "native_worker_launched":
            launch = event["launch_receipt"]
            assert launch["actually_launched"] and not launch["simulation_only"]
            job_path = Path(event["job_path"])
            job = read(job_path)
            launches.append({"event_path": str(path), "event_sha256": sha(path),
                             "chain": event["chain"], "target": launch["target"],
                             "process_identity": launch["process_identity"],
                             "job_path": str(job_path), "job_sha256": event["job_sha256"]})
            if job["resume"] is not None:
                resume = job["resume"]
                terminal = terminal_bindings[(job["chain"], resume["completed_steps"])]
                assert resume["checkpoint"] == terminal["checkpoint_reference"]
                assert resume["sha256"] == terminal["checkpoint_sha256"]
                resumes.append({"chain": job["chain"], "from_terminal_step": resume["completed_steps"],
                                "to_step": job["target_steps"], "complete_state_sha256": resume["complete_state_sha256"],
                                "best_checkpoint_rewind": False})
        if event["event"] == "stop_retaining_checkpoint":
            stops.append({"event_path": str(path), "event_sha256": sha(path), "details": event})

    observations = sorted((RUNTIME / "resource_observations").glob("*.json"))
    resource_path = observations[-1] if observations else None
    resource = read(resource_path) if resource_path else {}
    remote = resource.get("remote", {})
    workers = remote.get("workers", [])
    report = {"schema": "root_model_dream_live_snapshot_scientific_review_v1",
              "reviewed_at_utc": datetime.now(timezone.utc).isoformat(),
              "snapshot_state_path": str(state_path), "snapshot_state_sha256": sha(state_path),
              "snapshot_serial": pointer["serial"], "source_freeze_sha256": freeze_sha,
              "active_frozen_sources_unchanged": True, "simulation_only": False,
              "actual_native_launches": launches, "actual_terminal_state_resumes": resumes,
              "actual_stop_events": stops, "valid_completed_segment_count": len(rows),
              "reviewed_updates_only": sum(x["segment_updates"] for x in rows),
              "root_independent_local_dual_metric_recomputed": True,
              "all_bound_decoder_state_hash_gates_before_local_truth": True,
              "root_review_optimizer_updates": 0, "root_review_remote_calls": 0,
              "scalar_curve_reviews": rows,
              "current_scheduler_statuses_at_snapshot": {c["name"]: c["status"] for c in state["chains"]},
              "reserved_slots_not_actual_alive_workers": state["active_workers"],
              "latest_resource_receipt": str(resource_path) if resource_path else None,
              "latest_resource_receipt_sha256": sha(resource_path) if resource_path else None,
              "latest_resource_observed_at_utc": remote.get("observed_at_utc"),
              "latest_actual_alive_exact_research_worker_count": sum(w["identity_status"] == "alive_exact" for w in workers),
              "latest_gpu_aggregate_csv": remote.get("gpu_aggregate_csv"),
              "scientific_limits": [
                  "Reused development inner folds: adaptive selection is biased and is not blind confirmation.",
                  "FIT diagnostics are training diagnostics, not independent validation.",
                  "No measured official gain or new qualified submission; incumbent strong W07/C063 same-FIT recipe not rebuilt.",
                  "Small paired_se values are same-row score uncertainty, not independent training noise calibration.",
                  "One-vs-eight throughput has not been compared; fresh decoder/local audit serialization adds real latency.",
                  "Receipt controller_elapsed is captured before audit; audited feedback event time is the actual visibility authority.",
                  "Actual observed continuation/stop consumes model-designed frozen policy; predictor does not browse/write code itself.",
                  "Saved inference/state audits do not reconstruct all training trajectories or prove full Dream-RSI/RRSI."
              ],
              "promotion": False, "new_submission_zip": False}
    out = BASE / "reviews"
    out.mkdir(exist_ok=True)
    path = out / f"ROOT_LIVE_SNAPSHOT_{pointer['serial']:06d}_REVIEW.json"
    assert not path.exists(), "Root review is immutable; do not overwrite"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"path": str(path), "sha256": sha(path), "snapshot_serial": pointer["serial"],
                      "segments": len(rows), "reviewed_updates": report["reviewed_updates_only"],
                      "native_launches": len(launches), "terminal_resumes": resumes,
                      "curves": [{"chain": x["chain"], "curve": x["curve"]} for x in rows]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
