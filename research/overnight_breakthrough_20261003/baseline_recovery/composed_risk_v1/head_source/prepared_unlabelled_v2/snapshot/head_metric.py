"""External own-inner checkpoint selection; all unlabelled archives gate before truth.

This process never fits or invokes a model. It trusts only the saved-forward
proof bound by the frozen worker, and checks every archived artifact itself.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import head_common as common

EPOCHS = tuple(range(0, 121, 10))
RISKS = ("coefficient_scaled_single_expert_risk", "strict_OOF_W07_composed_output_risk")
QUERY_FIELDS = {"query_x", "query_ids", "query_parent", "names"}
OPTIMIZER_FIELDS = {"fit_x", "fit_y", "fit_ids", "fit_idx", "fit_parent", "names"}
PREDICTION_FIELDS = {"query_ids", "prediction", "parent"}


def ids_sha(values):
    import hashlib, json
    return hashlib.sha256(json.dumps([str(v) for v in values], ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


def _equal(a, b, message):
    a, b = np.asarray(a), np.asarray(b)
    if a.dtype != b.dtype or a.shape != b.shape or not np.array_equal(a, b):
        raise ValueError(message)


def _bound(record, stem, root=None):
    path = Path(record[stem + "_path"]).resolve()
    if root is not None and not path.is_relative_to(Path(root).resolve()):
        raise ValueError("Archive artifact escaped its own job output")
    common.check(path, record[stem + "_sha256"])
    return path


def _packet(path, fields, extract=None):
    with np.load(path, allow_pickle=False) as data:
        if set(data.files) != set(fields):
            raise ValueError("Forbidden or missing fields in physically isolated packet")
        return {key: data[key].copy() for key in (extract or fields)}


def _prediction(path, query):
    value = _packet(path, PREDICTION_FIELDS)
    _equal(value["query_ids"], query["query_ids"], "Prediction query ID/order differs")
    _equal(value["parent"], query["query_parent"], "Prediction query parent differs")
    p = value["prediction"]
    if p.shape != query["query_parent"].shape or not np.isfinite(p).all() or (p <= 0).any():
        raise ValueError("Checkpoint prediction is not finite positive Nx2")
    _equal(p[:, 0], query["query_parent"][:, 0], "Checkpoint changed canonical Iron")
    return value


def full_metric(truth, prediction):
    truth, prediction = np.asarray(truth, float), np.asarray(prediction, float)
    if (truth.ndim != 2 or truth.shape[1] != 2 or truth.shape != prediction.shape
            or not len(truth) or not np.isfinite(truth).all() or not np.isfinite(prediction).all()):
        raise ValueError("Inner metric requires finite aligned Nx2 arrays")
    denominator = np.abs(truth).sum(0)
    if (denominator <= 0).any():
        raise ValueError("Undefined inner WMAPE denominator")
    error = np.abs(truth - prediction)
    w = error.sum(0) / denominator
    return dict(mae_iron=float(error[:, 0].mean()), mae_time=float(error[:, 1].mean()),
                wmape_iron=float(w[0]), wmape_time=float(w[1]), score=float(100 - 50 * w.sum()))


def choose_epoch(truth, checkpoints):
    """Strict original-order '<' selector; epoch0 wins every exact tie."""
    if [point["epoch"] for point in checkpoints] != list(EPOCHS):
        raise ValueError("Selection requires all thirteen checkpoints in original order")
    best, selected, table = float("inf"), None, []
    for point in checkpoints:
        metric = full_metric(truth, point["prediction"])
        table.append(dict(epoch=point["epoch"], **metric))
        if metric["mae_time"] < best:
            best, selected = metric["mae_time"], point
    return selected, table


def _control(origin, matched_sources, query):
    for stem in ("job", "warm_checkpoint", "warm_metadata", "actual_control_RESULT",
                 "actual_control_model", "actual_control_prediction", "actual_control_curves", "parent_metadata"):
        _bound(origin, stem)
    old_job = common.read(origin["job_path"])
    result = common.read(origin["actual_control_RESULT_path"])
    if (result["status"] != "completed" or result["stage"] != "inner" or result["seed"] != 261001
            or result["job_sha256"] != origin["job_sha256"] or result["source_hashes"] != matched_sources
            or old_job["fold"] != origin["fold"] or old_job["stage"] != "inner"):
        raise ValueError("Actual original C063 control role/source/result differs")
    for stem in ("model", "prediction", "curves"):
        if (Path(result[stem + "_path"]).resolve() != Path(origin["actual_control_" + stem + "_path"]).resolve()
                or result[stem + "_sha256"] != origin["actual_control_" + stem + "_sha256"]):
            raise ValueError("Actual control RESULT artifact binding differs")
    value = _prediction(origin["actual_control_prediction_path"], query)
    return dict(origin=origin, result=result, prediction=value["prediction"])


def pre_metric_gate(sessionpath, session):
    """No metric-label file is opened, hashed or loaded in this phase."""
    training_path = Path(session["training_session_path"]).resolve()
    common.check(training_path, session["training_session_sha256"])
    runtime = common.read(training_path)
    common.sources(runtime)
    if runtime["sources"] != session["sources"]:
        raise ValueError("Metric and unlabelled runtime frozen sources differ")
    jobs = [str(Path(p).resolve()) for p in session["jobs"]]
    if len(jobs) != 6 or len(set(jobs)) != 6 or set(jobs) != set(runtime["jobs"]):
        raise ValueError("Exactly the six frozen unlabelled jobs are required")
    origins = {value["fold"]: value for value in session["origins"]}
    if len(session["origins"]) != 3 or set(origins) != {"dev0", "dev1", "dev2"}:
        raise ValueError("Exactly three original own-inner control origins are required")
    if set(session["metric_labels"]) != set(origins):
        raise ValueError("External metric-label routing differs from inner folds")
    records, controls, allocations, proofs = [], {}, set(), []
    for jobpath in jobs:
        common.check(jobpath, runtime["job_sha256"][jobpath])
        job = common.read(jobpath)
        out = Path(job["out"]).resolve()
        if not out.is_relative_to(Path(runtime["root"]).resolve() / "artifacts"):
            raise ValueError("Head artifact output escapes the frozen training root")
        resultpath = out / "RESULT.json"
        result = common.read(resultpath)
        if (result["status"] != "completed" or result["stage"] != "inner_training"
                or result["job_id"] != job["id"] or result["job_sha256"] != common.sha(jobpath)
                or result["source_hashes"] != runtime["sources"]
                or result["runtime_session_sha256"] != session["training_session_sha256"]
                or result["query_labels_entered_optimizer"] is not False
                or result["outer_or_official_truth_read"] is not False):
            raise ValueError("Unlabelled completed RESULT identity/source/truth gate differs")
        fold, risk = job["fold"], job["risk"]
        if (fold not in origins or risk not in RISKS or (fold, risk) in allocations
                or job["seed"] != 261001 or job["config"]["risk"] != risk
                or result["fold"] != fold or result["risk"] != risk):
            raise ValueError("Head fold/risk allocation differs from the six fixed jobs")
        allocations.add((fold, risk))
        for role in ("optimizer", "query"):
            bound = job[role + "_capsule"]
            common.check(bound["path"], bound["sha256"])
            if result[role + "_capsule_sha256"] != bound["sha256"]:
                raise ValueError("Completed capsule binding differs")
        fit_ids = _packet(job["optimizer_capsule"]["path"], OPTIMIZER_FIELDS, ("fit_ids",))["fit_ids"]
        query = _packet(job["query_capsule"]["path"], QUERY_FIELDS, ("query_ids", "query_parent"))
        ids, parent = query["query_ids"], query["query_parent"]
        if (ids.ndim != 1 or len(set(map(str, ids))) != len(ids) or set(map(str, fit_ids)) & set(map(str, ids))
                or parent.shape != (len(ids), 2) or not np.isfinite(parent).all() or (parent <= 0).any()):
            raise ValueError("Unlabelled FIT/query IDs or complete parent differ")
        if ids_sha(ids) != session["metric_labels"][fold]["query_ids_sha256"]:
            raise ValueError("Metric routing query ID hash differs before truth")
        if fold not in controls:
            controls[fold] = _control(origins[fold], session["matched_sources"], query)
        else:
            _equal(ids, controls[fold]["query_ids"], "Paired risk query ID order differs")
            _equal(parent, controls[fold]["parent"], "Paired risk query parent differs")
        controls[fold].update(query_ids=ids, parent=parent)
        runtime_origin = next(value for value in runtime["origins"] if value["fold"] == fold)
        if job["origin"] != runtime_origin:
            raise ValueError("Head job has a foreign unlabelled warm/parent origin")
        for stem in ("warm_checkpoint", "warm_metadata", "parent_metadata"):
            if (Path(runtime_origin[stem + "_path"]).resolve() != Path(origins[fold][stem + "_path"]).resolve()
                    or runtime_origin[stem + "_sha256"] != origins[fold][stem + "_sha256"]):
                raise ValueError("Metric and unlabelled same-FIT warm/parent origin differ")
        manifest_path = _bound(result, "checkpoint_manifest", out)
        manifest = common.read(manifest_path)
        if (manifest["job_id"] != job["id"] or manifest["completed_epochs"] != 120
                or manifest["checkpoint_epochs"] != list(EPOCHS)
                or [value["epoch"] for value in manifest["checkpoints"]] != list(EPOCHS)):
            raise ValueError("Incomplete or reordered thirteen-checkpoint archive")
        curves_path = _bound(result, "curves", out)
        curves = common.read(curves_path)
        if not isinstance(curves, list) or [value["epoch"] for value in curves] != list(EPOCHS):
            raise ValueError("Continuous unlabelled training curve epoch order differs")
        points = []
        for point in manifest["checkpoints"]:
            modelpath = _bound(point, "model", out)
            predictionpath = _bound(point, "prediction", out)
            curvepath = _bound(point, "curve", out)
            _bound(point, "training_state", out)  # Hash only; metric never unpickles optimizer/RNG state.
            if point["training_state_label_free"] is not True:
                raise ValueError("Checkpoint training-state label-free save proof is missing")
            curve = common.read(curvepath)
            if (curve["epoch"] != point["epoch"] or curve["risk"] != risk
                    or point["source_hashes"] != runtime["sources"] or point["saved_forward_exact"] is not True):
                raise ValueError("Checkpoint epoch or saved-forward proof differs")
            if curve != curves[EPOCHS.index(point["epoch"])]:
                raise ValueError("Checkpoint curve differs from continuous archive")
            data = _prediction(predictionpath, query)
            if point["epoch"] == 0:
                _equal(data["prediction"], parent, "Epoch0 must preserve complete query parent exactly")
            points.append(dict(point, prediction=data["prediction"]))
        if result["saved_forward_exact"] is not True or result["completed_epochs"] != 120:
            raise ValueError("Completed continuous training/replay proof missing")
        records.append(dict(job=job, job_path=jobpath, result=result, result_path=str(resultpath),
                            manifest=manifest, manifest_path=str(manifest_path), query=query, points=points))
        proofs.append(dict(job_id=job["id"], fold=fold, risk=risk, job_path=jobpath, job_sha256=common.sha(jobpath),
                           RESULT_path=str(resultpath), RESULT_sha256=common.sha(resultpath),
                           checkpoint_manifest_path=str(manifest_path), checkpoint_manifest_sha256=common.sha(manifest_path),
                           curves_path=str(curves_path), curves_sha256=common.sha(curves_path),
                           query_ids_sha256=ids_sha(ids), checkpoint_count=13, epochs=list(EPOCHS)))
    if allocations != {(fold, risk) for fold in origins for risk in RISKS}:
        raise ValueError("Missing own-inner paired risk allocation")
    common.sources(runtime)
    gatepath = Path(session["root"]).resolve() / "PRE_METRIC_GATE.json"
    gate = dict(schema="C063_external_inner_pre_metric_gate_v2", passed=True,
                metric_session_path=str(Path(sessionpath).resolve()), metric_session_sha256=common.sha(sessionpath),
                training_session_path=str(training_path), training_session_sha256=common.sha(training_path),
                source_hashes=session["sources"], jobs=proofs, old_control_origins=list(origins.values()),
                completed_jobs=6, checkpoint_count=78, all_model_prediction_curve_ID_hash_gates_passed=True,
                saved_forward_proofs_bound=True, training_state_hashes_checked=True,
                training_states_deserialized=False, training_state_label_free_proofs_bound=True,
                same_Iron_exact=True, labels_opened=False,
                metric_labels_hashed_or_loaded=False, outer_or_official_truth_read=False)
    common.save(gatepath, gate)
    return gatepath, records, controls


def run(sessionpath):
    sessionpath = Path(sessionpath).resolve()
    verified = common.verify_metric_session(sessionpath)
    session = verified[0] if isinstance(verified, tuple) else verified
    if session["schema"] != "C063_external_inner_metric_v2":
        raise ValueError("Only the external own-inner metric v2 session is allowed")
    runtime = common.read(session["training_session_path"])
    if (Path(__file__).resolve() != Path(runtime["snapshot"]).resolve() / "head_metric.py"
            or Path(common.__file__).resolve() != Path(runtime["snapshot"]).resolve() / "head_common.py"):
        raise ValueError("Launch only the frozen external metric and its frozen common module")
    gatepath, records, controls = pre_metric_gate(sessionpath, session)
    truths = {}
    # This is the first operation that may read any query target bytes.
    for fold, binding in session["metric_labels"].items():
        common.check(binding["path"], binding["sha256"])
        with np.load(binding["path"], allow_pickle=False) as archive:
            if (not {"query_ids", "selection_y"} <= set(archive.files)
                    or set(archive.files) & {"outer_y", "query_y", "test_labels", "official_y"}):
                raise ValueError("External own-inner label packet has forbidden or missing target roles")
            value = {key: archive[key].copy() for key in ("query_ids", "selection_y")}
        _equal(value["query_ids"], controls[fold]["query_ids"], "External own-inner label ID order differs")
        if ids_sha(value["query_ids"]) != binding["query_ids_sha256"]:
            raise ValueError("External metric label identity hash differs")
        truth = value["selection_y"]
        full_metric(truth, controls[fold]["parent"])
        truths[fold] = truth
    rows = []
    for record in records:
        job, result, fold = record["job"], record["result"], record["job"]["fold"]
        chosen, table = choose_epoch(truths[fold], record["points"])
        chosen_binding = {key: value for key, value in chosen.items() if key != "prediction"}
        candidate = full_metric(truths[fold], chosen["prediction"])
        original = full_metric(truths[fold], controls[fold]["prediction"])
        parent = full_metric(truths[fold], controls[fold]["parent"])
        selectedpath = Path(job["out"]) / "SELECTED.json"
        selected = dict(schema="C063_external_own_inner_epoch_selection_v2", status="selected_LOCAL_ONLY",
                        job_id=job["id"], fold=fold, risk=job["risk"], seed=261001,
                        selected_epoch=chosen["epoch"], selected_settings=dict(epochs=chosen["epoch"], coupling="bilinear", readout="direct", risk=job["risk"], member_coefficient_exact="59/1120"),
                        selection_rule="minimum own-inner Time MAE; strict < in epoch0,10,...120 order",
                        checkpoint=chosen_binding, checkpoint_metrics=table, candidate=candidate,
                        actual_old_C063_control=original, actual_W07_parent=parent,
                        delta_score_vs_old_C063=candidate["score"]-original["score"],
                        delta_score_vs_W07=candidate["score"]-parent["score"],
                        delta_time_mae_vs_old_C063=candidate["mae_time"]-original["mae_time"],
                        metric_session_path=str(sessionpath), metric_session_sha256=common.sha(sessionpath),
                        training_session_sha256=session["training_session_sha256"], source_hashes=session["sources"],
                        RESULT_path=record["result_path"], RESULT_sha256=common.sha(record["result_path"]),
                        checkpoint_manifest_path=record["manifest_path"], checkpoint_manifest_sha256=common.sha(record["manifest_path"]),
                        PRE_METRIC_GATE_path=str(gatepath), PRE_METRIC_GATE_sha256=common.sha(gatepath),
                        selection_labels_binding=session["metric_labels"][fold], actual_control_origin=controls[fold]["origin"],
                        selection_labels_entered_optimizer=False, outer_or_official_truth_read=False,
                        same_FIT_warm_member=True, local_only=True, no_submission_candidate_claim=True)
        common.save(selectedpath, selected)
        rows.append(dict(job_id=job["id"], fold=fold, risk=job["risk"], selected_epoch=chosen["epoch"],
                         SELECTED_path=str(selectedpath), SELECTED_sha256=common.sha(selectedpath), candidate=candidate,
                         actual_old_C063_control=original, actual_W07_parent=parent,
                         delta_score_vs_old_C063=selected["delta_score_vs_old_C063"],
                         delta_score_vs_W07=selected["delta_score_vs_W07"],
                         delta_time_mae_vs_old_C063=selected["delta_time_mae_vs_old_C063"]))
    comparisons = []
    for fold in ("dev0", "dev1", "dev2"):
        a, b = [next(row for row in rows if row["fold"] == fold and row["risk"] == risk) for risk in RISKS]
        comparisons.append(dict(fold=fold, scaled_SELECTED_sha256=a["SELECTED_sha256"], composed_SELECTED_sha256=b["SELECTED_sha256"],
                                composed_minus_scaled_score=b["candidate"]["score"]-a["candidate"]["score"],
                                composed_minus_scaled_time_mae=b["candidate"]["mae_time"]-a["candidate"]["mae_time"]))
    summary = dict(schema="C063_external_inner_metric_summary_v2", status="complete_LOCAL_ONLY", records=rows,
                   paired_risk_comparisons=comparisons, metric_session_sha256=common.sha(sessionpath),
                   training_session_sha256=session["training_session_sha256"], source_hashes=session["sources"],
                   PRE_METRIC_GATE_path=str(gatepath), PRE_METRIC_GATE_sha256=common.sha(gatepath),
                   only_own_inner_selection_labels_read=True, labels_received_by_optimizer=False,
                   outer_or_official_truth_read=False, no_submission_candidate_claim=True,
                   full_nested_858_protocol=False, official_byteexact_reproduction=False)
    summarypath = Path(session["root"]) / "SUMMARY.json"
    common.save(summarypath, summary)
    return dict(status="complete_LOCAL_ONLY", selected_jobs=6, SUMMARY_path=str(summarypath), SUMMARY_sha256=common.sha(summarypath))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--session", type=Path, required=True)
    print(run(parser.parse_args().session))
