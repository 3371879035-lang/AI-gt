"""Only after actual cache READY: finite gates and six configs; never launch."""
from __future__ import annotations
import argparse
import copy
import importlib.util
import shutil
from pathlib import Path
import numpy as np
import torch
from head_common import check, packet, read, save, sha, sources, verify_cache, verify_head_session

HERE = Path(__file__).resolve().parent
SOURCE_FILES = ("composed_risk_head.py", "warm_channel_coupling_original.py", "head_common.py",
                "head_prepare.py", "head_worker.py", "after_cache.py")


def _module(path):
    spec = importlib.util.spec_from_file_location("_after_cache_head_engineering", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _config(head, snapshot, origin, risk):
    return dict(coupling="bilinear", readout="direct", max_epochs=120, risk=risk,
                member_coefficient=head.MEMBER_COEFFICIENT,
                warm_checkpoint_path=origin["warm_checkpoint_path"],
                warm_checkpoint_sha256=origin["warm_checkpoint_sha256"],
                warm_source_path=str(snapshot / "distribution.py"),
                warm_source_sha256=sha(snapshot / "distribution.py"))


def _two_epochs(head, config, fit):
    """Engineering only: no query or selection argument enters optimization."""
    model = head.ComposedRiskHead(config, fit["names"].tolist(), 261001)
    state, logs = model.initialize(fit["fit_x"], fit["fit_y"])
    reference = head._reference_hash(model, state, logs)
    initial = copy.deepcopy(model.coupling.state_dict())
    truth = torch.tensor(fit["fit_y"][:, 1], dtype=torch.float64 if config["risk"] == head.COMPOSED_RISK else torch.float32)
    parent = torch.tensor(fit["fit_parent"][:, 1], dtype=torch.float64)
    optimizer = torch.optim.AdamW(model.coupling.parameters(), lr=.001, weight_decay=.01)
    random = np.random.default_rng(261001)
    for epoch in range(2):
        model.coupling.train()
        for batch in np.array_split(random.permutation(len(state)), max(1, int(np.ceil(len(state) / 256)))):
            change = model.coupling(state[batch])
            loss = head.risk_loss(config["risk"], logs[batch], change, truth[batch], model.loss_scale,
                                  parent_time=parent[batch], lower=model.lower, upper=model.upper)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite finite engineering objective")
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.coupling.parameters(), 2.)
            optimizer.step()
    if head._reference_hash(model, state, logs) != reference or any(p.requires_grad or p.grad is not None for p in model.original.parameters()):
        raise ValueError("Warm/reference changed in engineering optimization")
    model.epochs = 2
    return model, initial, reference


def _engineering(head, config, fit, query):
    names = fit["names"].tolist()
    cfg = {**config, "risk": head.ORIGINAL_RISK}
    original = head._original.fit_predict(cfg, fit["fit_x"], fit["fit_y"], fit["fit_parent"],
                                          query["query_x"], query["query_parent"], names, 261001,
                                          selected_settings={"epochs": 2, "coupling": "bilinear", "readout": "direct"})
    source_model, initial, reference = _two_epochs(head, cfg, fit)
    for name, value in original["model"].coupling.state_dict().items():
        if not torch.equal(value, source_model.coupling.state_dict()[name]):
            raise ValueError("Actual-FIT two-epoch original-risk source trajectory differs")
    if not np.array_equal(original["prediction"], source_model.predict(query["query_x"], query["query_parent"])):
        raise ValueError("Actual-FIT two-epoch original-risk query output differs")
    branches = {}
    for risk in (head.SCALED_RISK, head.COMPOSED_RISK):
        model, other_initial, other_reference = _two_epochs(head, {**config, "risk": risk}, fit)
        if reference != other_reference or any(not torch.equal(v, other_initial[k]) for k, v in initial.items()):
            raise ValueError("Risk controls do not share exact initialization/reference")
        out = model.predict(query["query_x"], query["query_parent"])
        if not np.isfinite(out).all() or not np.array_equal(out[:, 0], query["query_parent"][:, 0]):
            raise ValueError("Invalid two-epoch output or changed Iron")
        branches[risk] = dict(two_epochs=2, same_initialization=True, reference_sha256=other_reference,
                              query_labels_received_by_optimizer=False, reference_frozen=True)
    return dict(passed=True, actual_FIT_engineering_only=True, epochs_per_check=2,
                original_source_trajectory_exact=True, branches=branches,
                own_inner_selection_truth_used_for_optimization=False,
                complete_training_or_generalization_claim=False)


def prepare(cache_session_path, output_root):
    cache_session_path = Path(cache_session_path).resolve()
    ready_path = cache_session_path.with_name("READY.json")
    if not cache_session_path.exists() or not ready_path.exists():
        return dict(status="SOURCE_PREPARED_WAITING_CACHE_READY", jobs_prepared=0,
                    head_optimizer_started=False, no_wait_loop=True, no_head_launch=True)
    root = Path(output_root).resolve()
    sessionpath = root / "HEAD_SESSION.json"
    if sessionpath.exists():
        session = verify_head_session(sessionpath)
        if Path(session["cache_session_path"]).resolve() != cache_session_path:
            raise ValueError("Existing head session belongs to a different cache session")
        return dict(status="HEAD_CONFIGS_PREPARED", jobs_prepared=6, session_path=str(sessionpath),
                    session_sha256=sha(sessionpath), no_head_launch=True, jobs=session["jobs"])
    cache, ready, data_gate = verify_cache(cache_session_path)
    matched_path = cache_session_path.parent.parent / "matched_control" / "SESSION.json"
    check(cache["inventory_path"], cache["inventory_sha256"])
    inventory = read(cache["inventory_path"])
    check(matched_path, inventory["session_sha256"])
    matched = read(matched_path)
    sources(matched)
    if matched["original_C063_source_sha256"] != "4515dd7323713d52720a1b7261f9cf955dc4eea7e6a4a8f7ec93b83754f5ad0c":
        raise ValueError("Actual matched original source differs")
    tiny_path = HERE / "SYNTHETIC_CHECKS.json"
    tiny = read(tiny_path)
    if tiny["status"] != "synthetic_checks_passed_source_only" or tiny["official_rows_loaded"] is not False:
        raise ValueError("Necessary synthetic gate missing")
    for name, expected in tiny["source_sha256"].items():
        check(HERE / name, expected)
    continuation_path = HERE / "CONTINUATION_SOURCE_CHECKS.json"
    continuation = read(continuation_path)
    if continuation["status"] != "source_checks_passed_actual_prepare_not_run" or continuation["actual_FIT_optimizer_called"] is not False:
        raise ValueError("Finite continuation source-only checks are missing")
    for name, expected in continuation["source_sha256"].items():
        check(HERE / name, expected)
    snapshot = root / "snapshot"
    if snapshot.exists():
        raise ValueError("Preserve partial head snapshot; do not rebuild or overwrite it")
    snapshot.mkdir(parents=True)
    for name in SOURCE_FILES:
        shutil.copyfile(HERE / name, snapshot / name)
    warm_source = Path(matched["snapshot"]) / "distribution.py"
    check(warm_source, matched["warm_source_sha256"])
    shutil.copyfile(warm_source, snapshot / "distribution.py")
    source_hashes = {p.name: sha(p) for p in sorted(snapshot.iterdir()) if p.is_file()}
    head = _module(snapshot / "composed_risk_head.py")
    torch.set_num_threads(1)
    origins, engineering, jobs = [], [], []
    if {f["fold"] for f in data_gate["folds"]} != {"dev0", "dev1", "dev2"}:
        raise ValueError("Cache fold allocation differs")
    for fold in ("dev0", "dev1", "dev2"):
        old_job_path = matched_path.parent / "jobs" / (fold + "_C063_seed261001_inner.json")
        old_job = read(old_job_path)
        if old_job["stage"] != "inner" or old_job["fold"] != fold or Path(old_job["session"]).resolve() != matched_path.resolve():
            raise ValueError("Actual control job is not this own-inner fold")
        for key in ("context", "warm_checkpoint", "warm_metadata"):
            check(old_job[key], old_job[key + "_sha256"])
        result_path = Path(old_job["out"]) / "RESULT.json"
        result = read(result_path)
        if result["status"] != "completed" or result["job_sha256"] != sha(old_job_path) or result["source_hashes"] != matched["sources"] or result["seed"] != 261001:
            raise ValueError("Completed strong control binding differs")
        for stem in ("model", "prediction", "curves"):
            check(result[stem + "_path"], result[stem + "_sha256"])
        wm = read(old_job["warm_metadata"])
        if wm["source_sha256"] != matched["warm_source_sha256"] or wm["evaluation_labels_used"] is not False:
            raise ValueError("Own-FIT warm source/label role differs")
        context = packet(old_job["context"], ("fit_x", "fit_y", "fit_ids", "fit_idx", "query_x", "query_ids", "names", "query_parent", "selection_y"))
        control = packet(result["prediction_path"], ("query_ids", "prediction", "parent"))
        if not np.array_equal(control["query_ids"], context["query_ids"]) or not np.array_equal(control["parent"], context["query_parent"]):
            raise ValueError("Actual strong control query IDs or complete query parent differs")
        if not np.array_equal(wm["fit_idx"], context["fit_idx"]) or set(map(str, context["fit_ids"])) & set(map(str, context["query_ids"])):
            raise ValueError("Warm FIT or head FIT/query allocation differs")
        parent_meta_path = cache_session_path.parent / "assembled" / fold / "OOF_PARENT.json"
        meta = read(parent_meta_path)
        output = next(f for f in data_gate["folds"] if f["fold"] == fold)
        if meta["parent_sha256"] != output["parent_sha256"] or Path(meta["ready_path"]).resolve() != ready_path.resolve() or meta["ready_sha256"] != sha(ready_path):
            raise ValueError("OOF parent differs from the frozen cache data gate")
        p = packet(meta["parent_path"], ("fit_ids", "fit_idx", "parent"))
        provenance = dict(metadata_path=str(parent_meta_path), metadata_sha256=sha(parent_meta_path),
                          fit_ids=context["fit_ids"], fit_idx=context["fit_idx"], expected_sources=cache["sources"])
        head.validate_fit_parent(p["parent"], context["fit_x"], provenance)
        origin = dict(fold=fold, job_path=str(old_job_path), job_sha256=sha(old_job_path),
                      context_path=old_job["context"], context_sha256=old_job["context_sha256"],
                      warm_checkpoint_path=old_job["warm_checkpoint"], warm_checkpoint_sha256=old_job["warm_checkpoint_sha256"],
                      warm_metadata_path=old_job["warm_metadata"], warm_metadata_sha256=old_job["warm_metadata_sha256"],
                      actual_control_RESULT_path=str(result_path), actual_control_RESULT_sha256=sha(result_path),
                      actual_control_model_path=result["model_path"], actual_control_model_sha256=result["model_sha256"],
                      actual_control_prediction_path=result["prediction_path"], actual_control_prediction_sha256=result["prediction_sha256"],
                      actual_control_curves_path=result["curves_path"], actual_control_curves_sha256=result["curves_sha256"],
                      parent_metadata_path=str(parent_meta_path), parent_metadata_sha256=sha(parent_meta_path))
        fit = {k: context[k] for k in ("fit_x", "fit_y", "fit_ids", "fit_idx", "names")}
        fit["fit_parent"] = p["parent"]
        query = {k: context[k] for k in ("query_x", "query_ids", "query_parent", "names")}
        selection = {k: context[k] for k in ("query_ids", "selection_y")}
        paths = {}
        for role, data in (("optimizer", fit), ("query", query), ("selection", selection)):
            path = root / "contexts" / (fold + "_" + role + ".npz")
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():
                raise ValueError("Preserve partial prepared capsule: " + str(path))
            np.savez_compressed(path, **data)
            paths[role] = dict(path=str(path), sha256=sha(path))
        config = _config(head, snapshot, origin, head.COMPOSED_RISK)
        proof = _engineering(head, config, fit, query)
        proof.update(fold=fold, optimizer_selection_labels_physically_absent=True,
                     query_targets_physically_absent=True, source_hashes=source_hashes)
        engineering.append(proof)
        origins.append(origin)
        for risk, short in ((head.SCALED_RISK, "scaled"), (head.COMPOSED_RISK, "strict_composed")):
            job_id = fold + "_C063_" + short + "_seed261001_inner"
            path = root / "jobs" / (job_id + ".json")
            job = dict(id=job_id, kind="head", stage="inner", fold=fold, risk=risk, seed=261001,
                       session=str(sessionpath), out=str(root / "artifacts" / job_id),
                       optimizer_capsule=paths["optimizer"], query_capsule=paths["query"], selection_capsule=paths["selection"],
                       parent_metadata_path=str(parent_meta_path), parent_metadata_sha256=sha(parent_meta_path),
                       config=_config(head, snapshot, origin, risk), origin=origin,
                       no_outer_or_official_truth=True, original_control_refitted=False)
            save(path, job)
            jobs.append(str(path))
    gate_path = root / "ENGINEERING_GATE.json"
    gate = dict(schema="C063_heads_actual_FIT_finite_engineering_gate_v1", passed=True, folds=engineering,
                source_hashes=source_hashes, cache_session_sha256=sha(cache_session_path),
                actual_control_jobs_refitted=False, engineering_only_two_epoch_comparisons=True,
                fold_count=3, two_epoch_optimizer_calls=12, new_risk_engineering_calls=6,
                short_original_equivalence_calls=6, total_engineering_FIT_epochs=24,
                long_head_training_started=False, outer_truth_read=False, original689_read=False)
    save(gate_path, gate)
    session = dict(schema="C063_two_risk_inner_head_session_v1", root=str(root), snapshot=str(snapshot), sources=source_hashes,
                   python="D:/python/python.exe", jobs=jobs, job_count=6, job_sha256={p: sha(p) for p in jobs},
                   cache_session_path=str(cache_session_path), cache_session_sha256=sha(cache_session_path),
                   cache_READY_path=str(ready_path), cache_READY_sha256=sha(ready_path), cache_sources=cache["sources"],
                   matched_session_path=str(matched_path), matched_session_sha256=sha(matched_path), matched_sources=matched["sources"],
                   engineering_gate_path=str(gate_path), engineering_gate_sha256=sha(gate_path),
                   tiny_gate_path=str(tiny_path), tiny_gate_sha256=sha(tiny_path),
                   continuation_source_gate_path=str(continuation_path), continuation_source_gate_sha256=sha(continuation_path), origins=origins,
                   no_outer_jobs=True, original_actual_control_refitted=False, root_controls_launch=True)
    session["runtime_versions"] = dict(torch=torch.__version__, numpy=np.__version__)
    save(sessionpath, session)
    verify_head_session(sessionpath)
    handoff = dict(status="HEAD_CONFIGS_PREPARED", jobs_prepared=6, session_path=str(sessionpath), session_sha256=sha(sessionpath),
                   snapshot=str(snapshot), launch_script=str(snapshot / "head_worker.py"), jobs=jobs,
                   no_head_launch=True, actual_FIT_engineering_gate_passed=True, outer_jobs_prepared=0)
    handoff.update(two_epoch_optimizer_calls=12, new_risk_engineering_calls=6,
                   short_original_equivalence_calls=6, total_engineering_FIT_epochs=24)
    save(root / "HEAD_PREPARED.json", handoff)
    return handoff


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-session", type=Path, default=HERE.parent / "SESSION.json")
    parser.add_argument("--output-root", type=Path, default=HERE / "prepared")
    args = parser.parse_args()
    print(prepare(args.cache_session, args.output_root))
