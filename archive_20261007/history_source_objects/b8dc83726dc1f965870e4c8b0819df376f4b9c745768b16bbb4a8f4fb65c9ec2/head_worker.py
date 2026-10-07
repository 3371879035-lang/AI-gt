"""One explicitly launched inner head job; never schedules another process."""
from __future__ import annotations
import argparse
import os
import sys
import time
import traceback
from pathlib import Path
from head_common import check, identity, offline, packet, read, save, sha, verify_head_session


def run(jobpath):
    jobpath = Path(jobpath).resolve()
    job = read(jobpath)  # Only routing metadata is read before identity is saved.
    out = Path(job["out"]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    save(out / "WORKER.json", dict(identity=identity(), job_path=str(jobpath), job_sha256=sha(jobpath),
                                   first_action_before_data_or_optimizer=True))
    started = time.monotonic()
    try:
        if Path(sys.executable).resolve() != Path("D:/python/python.exe").resolve() or not sys.flags.utf8_mode or not sys.dont_write_bytecode:
            raise ValueError("Use only D:\\python\\python.exe -X utf8 -B")
        if (out / "RESULT.json").exists():
            raise ValueError("Completed head job must not be refitted")
        offline()
        for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            os.environ[name] = "1"
        import numpy as np
        import torch
        import composed_risk_head as head
        import head_common
        torch.set_num_threads(1)
        session = verify_head_session(job["session"])
        snapshot = Path(session["snapshot"]).resolve()
        for loaded, filename in ((__file__, "head_worker.py"), (head.__file__, "composed_risk_head.py"),
                                 (head_common.__file__, "head_common.py")):
            if Path(loaded).resolve() != snapshot / filename:
                raise ValueError("Launch only the frozen snapshot worker and its frozen modules")
        if str(jobpath) not in session["job_sha256"] or sha(jobpath) != session["job_sha256"][str(jobpath)]:
            raise ValueError("Head job differs from the frozen six-job session")
        if not out.is_relative_to(Path(session["root"]).resolve() / "artifacts"):
            raise ValueError("Head output escaped its isolated artifact directory")
        if job["stage"] != "inner" or job["risk"] not in (head.SCALED_RISK, head.COMPOSED_RISK) or job["seed"] != 261001 or job["config"]["risk"] != job["risk"]:
            raise ValueError("Only the six fixed new own-inner risk jobs are supported")
        for role in ("optimizer", "query", "selection"):
            binding = job[role + "_capsule"]
            check(binding["path"], binding["sha256"])
        fit = packet(job["optimizer_capsule"]["path"], ("fit_x", "fit_y", "fit_ids", "fit_idx", "fit_parent", "names"))
        query = packet(job["query_capsule"]["path"], ("query_x", "query_ids", "query_parent", "names"))
        selection = packet(job["selection_capsule"]["path"], ("query_ids", "selection_y"))
        if set(map(str, fit["fit_ids"])) & set(map(str, query["query_ids"])) or not np.array_equal(query["query_ids"], selection["query_ids"]):
            raise ValueError("Own-inner FIT/query/selection IDs differ")
        if not np.array_equal(fit["names"], query["names"]) or len(np.unique(fit["fit_idx"])) != len(fit["fit_idx"]):
            raise ValueError("Feature names or FIT identity coverage differs")
        origin = next(v for v in session["origins"] if v["fold"] == job["fold"])
        if origin != job["origin"] or origin["parent_metadata_sha256"] != job["parent_metadata_sha256"]:
            raise ValueError("Actual same-FIT warm/control/parent origin changed")
        config = job["config"]
        if config["warm_checkpoint_path"] != origin["warm_checkpoint_path"] or config["warm_checkpoint_sha256"] != origin["warm_checkpoint_sha256"]:
            raise ValueError("Head warm checkpoint differs from its actual control")
        if Path(config["warm_source_path"]).resolve() != Path(session["snapshot"]).resolve() / "distribution.py" or config["warm_source_sha256"] != session["sources"]["distribution.py"]:
            raise ValueError("Head warm source differs from the frozen snapshot")
        provenance = dict(metadata_path=job["parent_metadata_path"], metadata_sha256=job["parent_metadata_sha256"],
                          fit_ids=fit["fit_ids"], fit_idx=fit["fit_idx"], expected_sources=session["cache_sources"])
        head.validate_fit_parent(fit["fit_parent"], fit["fit_x"], provenance)
        # Selection labels are in a separate physical packet and are used only
        # by the checkpoint selector inside the verified source function.
        result = head.fit_predict(config, fit["fit_x"], fit["fit_y"], fit["fit_parent"],
                                  query["query_x"], query["query_parent"], fit["names"].tolist(), 261001,
                                  selection_y=selection["selection_y"], phase="inner_selection",
                                  fit_parent_provenance=provenance)
        modelpath = out / "model.joblib"
        result["model"].save(modelpath)
        restored = head.ComposedRiskHead.load(modelpath)
        prediction = result["prediction"]
        if not np.array_equal(prediction, restored.predict(query["query_x"], query["query_parent"])):
            raise ValueError("Saved head inference is not exact")
        if not np.array_equal(prediction[:, 0], query["query_parent"][:, 0]) or not np.isfinite(prediction).all() or (prediction <= 0).any():
            raise ValueError("Head output is invalid or changed the original Iron")
        with (out / "prediction.npz").open("wb") as handle:
            np.savez_compressed(handle, query_ids=query["query_ids"], prediction=prediction, parent=query["query_parent"])
        save(out / "CURVES.json", result["curves"])
        record = dict(status="completed", job_id=job["id"], kind="head", stage="inner", fold=job["fold"],
                      risk=job["risk"], seed=261001, job_sha256=sha(jobpath), head_session_sha256=sha(job["session"]),
                      source_hashes=session["sources"], cache_session_sha256=session["cache_session_sha256"],
                      cache_READY_sha256=session["cache_READY_sha256"], selected_settings=result["selected_settings"],
                      selected_iterations=result["selected_iterations"], model_path=str(modelpath), model_sha256=sha(modelpath),
                      prediction_path=str(out / "prediction.npz"), prediction_sha256=sha(out / "prediction.npz"),
                      curves_path=str(out / "CURVES.json"), curves_sha256=sha(out / "CURVES.json"),
                      parent_metadata_sha256=job["parent_metadata_sha256"], actual_control_RESULT_sha256=origin["actual_control_RESULT_sha256"],
                      immutable_reference_sha256=result["immutable_reference_sha256"], coupling_initialization_sha256=result["coupling_initialization_sha256"],
                      member_coefficient_exact="59/1120", old_Iron_exact=True, original_control_refitted=False,
                      own_inner_time_mae=float(abs(prediction[:, 1] - selection["selection_y"][:, 1]).mean()),
                      own_inner_time_wmape=float(abs(prediction[:, 1] - selection["selection_y"][:, 1]).sum() / abs(selection["selection_y"][:, 1]).sum()),
                      query_labels_entered_optimizer=False, outer_or_official_truth_read=False,
                      local_only=True, no_submission_candidate_claim=True, elapsed_seconds=time.monotonic() - started)
        record["runtime_versions"] = dict(torch=torch.__version__, numpy=np.__version__, python=sys.version)
        save(out / "RESULT.json", record)
        return {"status": "completed", "job_id": job["id"], "RESULT": str(out / "RESULT.json")}
    except Exception:
        save(out / "FAILED.json", dict(job_id=job["id"], job_sha256=sha(jobpath), traceback=traceback.format_exc()))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", type=Path, required=True)
    args = parser.parse_args()
    print(run(args.job))
