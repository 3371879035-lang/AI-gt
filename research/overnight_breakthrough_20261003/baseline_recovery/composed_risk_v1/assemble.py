"""Assemble strict calibrated INNER W07 OOF parents after all blind jobs finish.

No fitting, model inference, targets, outer scores or configuration selection.
Only requested feature/identity/prediction fields are extracted from NPZ files.
"""
from pathlib import Path
import argparse
import numpy as np
from common import read, save, sha, array_sha, ids_sha, fingerprint, verify_sources, completed_job

REQUIRED_JOB_COUNT = 378
CANONICAL_SEEDS = (260927, 260928, 260931, 260932, 260933, 260934)
FEATURE_FIELDS = ("fit_x", "fit_ids", "fit_idx", "query_x", "query_ids", "query_idx", "names")
CAPSULE_FIELDS = frozenset(FEATURE_FIELDS + ("fit_y",))


def _same(actual, expected, message):
    actual, expected = np.asarray(actual), np.asarray(expected)
    if actual.dtype != expected.dtype or actual.shape != expected.shape or not np.array_equal(actual, expected):
        raise ValueError(message)


def _bound(record, stem):
    path = Path(record[stem + "_path"])
    if sha(path) != record[stem + "_sha256"]:
        raise ValueError("Bound " + stem + " artifact changed")
    return path


def _packet(path, fields):
    with np.load(path, allow_pickle=False) as archive:
        if not set(fields) <= set(archive.files):
            raise ValueError("Bound packet is missing approved fields")
        return {field: archive[field].copy() for field in fields}


def _role_indices(value, rows):
    value = np.asarray(value)
    if value.ndim != 1 or value.dtype.kind not in "iu" or not len(value):
        raise ValueError("Role requires nonempty integer global indices")
    if len(np.unique(value)) != len(value) or np.any(value < 0) or np.any(value >= rows):
        raise ValueError("Role global indices repeat or exceed protocol")
    return value.astype(np.int64, copy=False)


def _recipe(sci):
    members, roles = sci["members"], sci["roles"]
    if len(members) != 19 or [m["index"] for m in members] != list(range(19)):
        raise ValueError("W07 requires the original ordered nineteen members")
    if len({(m["tag"], m["seed"]) for m in members}) != 19 or len(sci["jobs"]) != 13:
        raise ValueError("W07 unique member/teacher recipe changed")
    base, top = roles["base6"], roles["top16"]
    if (len(base) != 7 or len(top) != 16 or len(set(base)) != 7 or len(set(top)) != 16
            or set(base) | set(top) != set(range(19)) or len(set(base) & set(top)) != 4):
        raise ValueError("W07 seven/sixteen role pools changed")
    if (members[6]["seed"] != 260975 or members[6]["tag"] != "base"
            or 6 not in base or 6 not in top):
        raise ValueError("W07 warm index6 dual-pool role changed")
    rebuilt = {m["rebuilt_job"] for m in members if "rebuilt_job" in m}
    if rebuilt != set(sci["jobs"]):
        raise ValueError("W07 rebuilt member identities differ from thirteen jobs")
    return members, roles


def raw_formula(sci, canonicalparts, member_pred_byid):
    """Return one-dimensional raw W07 Time in the original member/summation order."""
    members, roles = _recipe(sci)
    def part(short, long):
        return np.asarray(canonicalparts[short] if short in canonicalparts else canonicalparts[long])
    canonical = part("prediction", "canonical_prediction")
    experts = part("expert_times", "canonical_expert_times")
    baseline = part("actual_baseline_time", "canonical_actual_baseline_time")
    if canonical.ndim != 2 or canonical.shape[1] != 2 or not len(canonical):
        raise ValueError("Canonical query pair has an invalid shape")
    n = len(canonical)
    if experts.shape != (6, n) or baseline.shape != (n,) or set(member_pred_byid) != set(sci["jobs"]):
        raise ValueError("Canonical components/member bank differ from original W07 schema")
    bank = []
    for member in members:
        if "rebuilt_job" in member:
            value = np.asarray(member_pred_byid[member["rebuilt_job"]])
        else:
            if member["tag"] != "base" or member["seed"] not in CANONICAL_SEEDS:
                raise ValueError("Canonical shared expert member changed")
            value = experts[CANONICAL_SEEDS.index(member["seed"])]
        if value.shape != (n,) or not np.isfinite(value).all() or np.any(value <= 0):
            raise ValueError("W07 member predictions are not finite positive query vectors")
        bank.append(value)
    if not np.isfinite(canonical).all() or not np.isfinite(baseline).all() or np.any(canonical <= 0):
        raise ValueError("Canonical query predictions/components are invalid")
    matrix = np.asarray(bank, float)
    time = .5 * (.7 * baseline + .3 * matrix[roles["base6"]].mean(0)) + .5 * matrix[roles["top16"]].mean(0)
    if not np.isfinite(time).all():
        raise ValueError("Nonfinite raw W07 composition")
    return time


def _verify_canonical(metadata_path, manifest_path, models_path, fit, query, session):
    meta, manifest = read(metadata_path), read(manifest_path)
    identity = fingerprint(dict(fit=fit.tolist(), query=query.tolist(), dataset=session["dataset_sha256"],
                                recipe=session["canonical_recipe_sha256"]))
    if (meta["identity"] != identity or meta["kind"] != "canonical_fixed_T2_seven_network_v1"
            or meta["train_rows"] != len(fit) or meta["eval_rows"] != len(query)
            or meta.get("fit_labels_only") is not True or meta.get("query_target_fields") is not False
            or meta.get("fitted_full_data_model_loaded") is not False
            or meta.get("canonical_seven_network_lineage") is not True
            or sha(manifest_path) != meta["models_manifest_sha256"]):
        raise ValueError("Canonical FIT roles/recipe/source/label metadata differ")
    expected_models = {"v20y.joblib", "mdv2_preprocessing_teacher.joblib", "mdv2_net.pt", "mdv2_bounds.json",
                       "upstream_expert_260927.pt"} | {"expert_" + str(seed) + ".pt" for seed in CANONICAL_SEEDS}
    if set(manifest["models"]) != expected_models:
        raise ValueError("Canonical manifest is not the complete eleven-artifact/seven-network recipe")
    for name, digest in manifest["models"].items():
        if sha(Path(models_path) / name) != digest:
            raise ValueError("Canonical saved model changed")
    for name, digest in manifest["sources"].items():
        if sha(Path(session["snapshot"]) / "canonical_source" / name) != digest:
            raise ValueError("Canonical source dependency changed")
    saved_path = Path(metadata_path).parent / "prediction.npy"
    if sha(saved_path) != meta["prediction_sha256"]:
        raise ValueError("Canonical saved query prediction changed")
    return meta, np.load(saved_path, allow_pickle=False)


def _check_world(z, fit, query, provider, row_position, session):
    _same(z["fit_idx"], fit, "World FIT order differs")
    _same(z["query_idx"], query, "World query order differs")
    if set(fit) & set(query):
        raise ValueError("Teacher FIT/query overlap")
    if z["names"].tolist() != session["protocol"]["feature_names"]:
        raise ValueError("World canonical feature names/order differ")
    for role, indices in (("fit", fit), ("query", query)):
        if not set(indices).issubset(row_position):
            raise ValueError("World escapes the current inner FIT provider")
        positions = np.asarray([row_position[int(i)] for i in indices], dtype=np.int64)
        _same(z[role + "_ids"], provider["fit_ids"][positions], "World identities differ from provider")
        _same(z[role + "_x"], provider["fit_x"][positions], "World features differ from provider")


def _verify_member(record, fit, query, sci, session, *, identity=None):
    jid = record["job_id"]
    if jid not in sci["jobs"]:
        raise ValueError("Member record does not name an original W07 teacher job")
    metadata_path = _bound(record, "metadata")
    weights_path = _bound(record, "weights")
    prediction_path = _bound(record, "prediction")
    meta = read(metadata_path)
    expected = fingerprint(dict(job=sci["jobs"][jid], fit_indices=fit.tolist(),
                                data=session["dataset_sha256"], source=session["warm_source_sha256"]))
    if (meta["identity"] != expected or meta["job"] != sci["jobs"][jid]
            or meta["source_sha256"] != session["warm_source_sha256"]
            or meta.get("evaluation_labels_used") is not False
            or meta["weights_sha256"] != sha(weights_path)
            or identity is not None and identity != expected):
        raise ValueError("W07 member FIT/recipe/weights/label identity differs")
    _same(np.asarray(meta["fit_idx"], dtype=np.int64), fit, "W07 member FIT role order differs")
    if "query_idx" in meta:
        _same(np.asarray(meta["query_idx"], dtype=np.int64), query, "W07 member query role differs")
    with np.load(prediction_path, allow_pickle=False) as packet:
        if not {"query_ids", "prediction"} <= set(packet.files) or any(k in packet.files for k in ("query_y", "selection_y", "outer_y")):
            raise ValueError("W07 prediction packet contains unapproved query fields")
        result = {key: packet[key].copy() for key in packet.files if key in ("query_ids", "query_idx", "prediction")}
    if "query_idx" in result:
        _same(result["query_idx"], query, "W07 member prediction global role differs")
    return result, dict(job_id=jid, identity=expected, metadata_path=str(metadata_path), metadata_sha256=sha(metadata_path),
                        weights_path=str(weights_path), weights_sha256=sha(weights_path),
                        prediction_path=str(prediction_path), prediction_sha256=sha(prediction_path))


def _raw_world(raw, provider, row_position, session):
    fit = _role_indices(raw["fit_idx"], session["protocol"]["rows"])
    query = _role_indices(raw["query_idx"], session["protocol"]["rows"])
    if set(fit) | set(query) != set(row_position):
        raise ValueError("Raw teacher split does not partition current inner FIT")
    context = Path(raw["context"])
    if sha(context) != raw["context_sha256"]:
        raise ValueError("Pinned raw world context changed")
    fields = FEATURE_FIELDS + ("canonical_prediction", "canonical_expert_times", "canonical_actual_baseline_time")
    z = _packet(context, fields)
    _check_world(z, fit, query, provider, row_position, session)
    metadata_path = _bound(raw, "canonical_metadata")
    manifest_path = _bound(raw, "canonical_manifest")
    models_path = Path(raw.get("canonical_models_path", manifest_path.parent))
    cm, cached = _verify_canonical(metadata_path, manifest_path, models_path, fit, query, session)
    _same(z["canonical_prediction"], cached, "Raw world canonical forward differs from its saved query prediction")
    complete_time = .5 * z["canonical_actual_baseline_time"] + .5 * z["canonical_expert_times"].mean(0)
    if not np.array_equal(complete_time, z["canonical_prediction"][:, 1]):
        raise ValueError("Raw canonical parts do not reconstruct complete T2 Time exactly")
    members, proof = {}, []
    for record in raw["members"]:
        packet, detail = _verify_member(record, fit, query, session["scientific_recipe"], session)
        if record["job_id"] in members:
            raise ValueError("Repeated raw member job")
        _same(packet["query_ids"], z["query_ids"], "Raw W07 member query IDs/order differ")
        members[record["job_id"]] = packet["prediction"]
        proof.append(detail)
    value = np.column_stack((z["canonical_prediction"][:, 0], raw_formula(session["scientific_recipe"], z, members)))
    roleproof = dict(role=raw["role"], fit_idx=fit.tolist(), query_idx=query.tolist(),
                     fit_ids_sha256=ids_sha(z["fit_ids"]), query_ids_sha256=ids_sha(z["query_ids"]),
                     context=str(context), context_sha256=sha(context), canonical_identity=cm["identity"],
                     canonical_metadata_path=str(metadata_path), canonical_metadata_sha256=sha(metadata_path),
                     canonical_manifest_path=str(manifest_path), canonical_manifest_sha256=sha(manifest_path), members=proof)
    return dict(fit=fit, query=query, z=z, value=value, proof=roleproof)


def _nested_world(role, raw, provider, row_position, session, completed, used):
    fit = _role_indices(role["fit_idx"], session["protocol"]["rows"])
    query = _role_indices(role["query_idx"], session["protocol"]["rows"])
    if set(fit) | set(query) != set(raw["fit"]) or (set(fit) | set(query)) & set(raw["query"]):
        raise ValueError("Nested calibration teacher includes raw heldout rows or escapes calFIT")
    capsule_path = Path(role["capsule"])
    if sha(capsule_path) != role["capsule_sha256"]:
        raise ValueError("Nested blind capsule changed")
    with np.load(capsule_path, allow_pickle=False) as archive:
        if set(archive.files) != CAPSULE_FIELDS:
            raise ValueError("Nested capsule field schema is not physically blind")
        z = {field: archive[field].copy() for field in FEATURE_FIELDS}
    _check_world(z, fit, query, provider, row_position, session)
    jobs = role["jobs"]
    if set(jobs["members"]) != set(session["scientific_recipe"]["jobs"]):
        raise ValueError("Nested calibration lacks the exact thirteen W07 teachers")
    def result(path, kind):
        key = str(Path(path).resolve())
        if key not in completed or key in used:
            raise ValueError("Nested job is not a unique required completed job")
        job, record = completed[key]
        used.add(key)
        if job["kind"] != kind or Path(job["capsule"]).resolve() != capsule_path.resolve() or job["capsule_sha256"] != role["capsule_sha256"]:
            raise ValueError("Nested completed job capsule/kind differs")
        if job["fit_indices_sha256"] != fingerprint(fit.tolist()) or job["query_indices_sha256"] != fingerprint(query.tolist()):
            raise ValueError("Nested completed job role hash differs")
        return job, record
    cj, cr = result(jobs["canonical"], "canonical")
    cm, cached = _verify_canonical(cr["metadata_path"], cr["manifest_path"], cr["models_path"], fit, query, session)
    cz = _packet(cr["prediction_path"], ("query_ids", "query_idx", "prediction", "canonical_expert_times", "canonical_actual_baseline_time"))
    _same(cz["query_ids"], z["query_ids"], "Nested canonical query IDs differ")
    _same(cz["query_idx"], query, "Nested canonical query global order differs")
    _same(cz["prediction"], cached, "Nested canonical saved prediction differs")
    mm = read(cr["model_metadata_path"])
    _same(np.asarray(mm["fit_idx"], dtype=np.int64), fit, "Canonical bridge FIT scope differs")
    _same(np.asarray(mm["query_idx"], dtype=np.int64), query, "Canonical bridge query scope differs")
    if cr["canonical_identity"] != cm["identity"] or cj["identity"] != cm["identity"]:
        raise ValueError("Nested canonical identity differs")
    members, proofs = {}, []
    for jid, path in jobs["members"].items():
        mj, mr = result(path, "member")
        if mj["member_job"] != session["scientific_recipe"]["jobs"][jid]:
            raise ValueError("Nested member instruction differs from the fixed scientific recipe")
        packet, detail = _verify_member(dict(mr, job_id=jid), fit, query, session["scientific_recipe"], session, identity=mj["identity"])
        _same(packet["query_ids"], z["query_ids"], "Nested W07 member query IDs differ")
        members[jid] = packet["prediction"]
        proofs.append(detail)
    value = np.column_stack((cz["prediction"][:, 0], raw_formula(session["scientific_recipe"], cz, members)))
    proof = dict(role=role["role"], raw_role=role["raw_role"], fit_idx=fit.tolist(), query_idx=query.tolist(),
                 capsule=str(capsule_path), capsule_sha256=sha(capsule_path),
                 fit_ids_sha256=ids_sha(z["fit_ids"]), query_ids_sha256=ids_sha(z["query_ids"]),
                 canonical_job=str(jobs["canonical"]), canonical_identity=cm["identity"],
                 canonical_RESULT_sha256=sha(Path(cj["out"]) / "RESULT.json"), members=proofs,
                 calibration_teacher_excludes_heldout_rows=True)
    return dict(fit=fit, query=query, z=z, value=value, canonical=cz["prediction"], proof=proof)


def _save_equal_json(path, value):
    if Path(path).exists():
        if read(path) != value:
            raise ValueError("Existing assembled evidence differs; preserve it for explicit recovery")
    else:
        save(path, value)


def assemble(sessionpath):
    sessionpath = Path(sessionpath).resolve()
    root, session = sessionpath.parent, read(sessionpath)
    verify_sources(session)
    _recipe(session["scientific_recipe"])
    if session["scientific_recipe"]["source_sha256"] != session["warm_source_sha256"]:
        raise ValueError("Scientific warm source differs")
    jobpaths = [str(Path(path).resolve()) for path in session["jobs"]]
    if len(jobpaths) != REQUIRED_JOB_COUNT or len(set(jobpaths)) != REQUIRED_JOB_COUNT:
        raise ValueError("Exactly 378 unique completed nested cache jobs are required")
    completed = {path: completed_job(path, session) for path in jobpaths}
    used, outputs = set(), []
    folds = session["folds"]
    if isinstance(folds, dict):
        folds = [dict(value, fold=value.get("fold", key)) for key, value in folds.items()]
    if len(folds) != 3 or {fold["fold"] for fold in folds} != {"dev0", "dev1", "dev2"}:
        raise ValueError("Only the three declared development inner FIT folds are supported")
    for fold in folds:
        provider_path = Path(fold["provider"])
        if sha(provider_path) != fold.get("provider_sha256", fold.get("path_sha256")):
            raise ValueError("Inner FIT provider changed")
        provider = _packet(provider_path, ("fit_x", "fit_ids", "fit_idx", "names"))
        fit_idx = _role_indices(provider["fit_idx"], session["protocol"]["rows"])
        _same(provider["fit_idx"], fit_idx, "Provider index dtype is not canonical int64")
        if (provider["fit_x"].shape != (len(fit_idx), len(provider["names"])) or not np.isfinite(provider["fit_x"]).all()
                or provider["fit_ids"].shape != (len(fit_idx),) or len(set(map(str, provider["fit_ids"]))) != len(fit_idx)
                or provider["names"].tolist() != session["protocol"]["feature_names"]):
            raise ValueError("Inner FIT feature/identity provider schema differs")
        row_position = {int(v): i for i, v in enumerate(fit_idx)}
        parent = np.full((len(fit_idx), 2), np.nan, dtype=np.float64)
        coverage = np.zeros(len(fit_idx), dtype=np.int64)
        rawproofs, nestedproofs, rawnames = [], [], set()
        if len(fold["raw_roles"]) != 3 or len(fold["nested_roles"]) != 9:
            raise ValueError("Each inner FIT requires three raw and nine nested calibration worlds")
        for role in fold["raw_roles"]:
            if role["role"] in rawnames:
                raise ValueError("Repeated raw role")
            rawnames.add(role["role"])
            raw = _raw_world(role, provider, row_position, session)
            nested = [r for r in fold["nested_roles"] if r["raw_role"] == role["role"]]
            if len(nested) != 3 or len({r["role"] for r in nested}) != 3:
                raise ValueError("Raw FIT requires exactly its original three ordered calibration worlds")
            worlds = [_nested_world(r, raw, provider, row_position, session, completed, used) for r in nested]
            count = {int(v): 0 for v in raw["fit"]}
            for world in worlds:
                for index in world["query"]:
                    count[int(index)] += 1
            if set(count.values()) != {1}:
                raise ValueError("Nested calibration query coverage is not exactly once on its own FIT")
            shift = float(np.mean(np.concatenate([w["value"][:, 1] - w["canonical"][:, 1] for w in worlds])))
            calibrated = raw["value"].copy()
            calibrated[:, 1] -= shift
            if not np.isfinite(calibrated).all() or np.any(calibrated <= 0):
                raise ValueError("Strict calibrated W07 prediction is invalid")
            _same(calibrated[:, 0], raw["z"]["canonical_prediction"][:, 0], "Calibration changed Iron")
            positions = np.asarray([row_position[int(v)] for v in raw["query"]], dtype=np.int64)
            parent[positions] = calibrated
            coverage[positions] += 1
            raw["proof"].update(calibration_shift=shift, calibration_truth_used=False,
                                calibration_concat_order=[w["proof"]["role"] for w in worlds])
            rawproofs.append(raw["proof"])
            nestedproofs.extend(w["proof"] for w in worlds)
        if not np.all(coverage == 1) or not np.isfinite(parent).all() or np.any(parent <= 0):
            raise ValueError("Complete strict inner OOF parent coverage/validity failed")
        if {r["raw_role"] for r in fold["nested_roles"]} != rawnames:
            raise ValueError("Nested role points to an unknown raw world")
        directory = root / "assembled" / fold["fold"]
        directory.mkdir(parents=True, exist_ok=True)
        packet_path = directory / "OOF_PARENT.npz"
        if packet_path.exists():
            stored = _packet(packet_path, ("fit_ids", "fit_idx", "parent"))
            for field, value in (("fit_ids", provider["fit_ids"]), ("fit_idx", fit_idx), ("parent", parent)):
                _same(stored[field], value, "Existing OOF parent differs; preserve partial evidence")
        else:
            temporary = packet_path.with_name(packet_path.name + ".partial")
            with temporary.open("wb") as handle:
                np.savez_compressed(handle, fit_ids=provider["fit_ids"], fit_idx=fit_idx, parent=parent)
            temporary.replace(packet_path)
        outputs.append(dict(fold=fold["fold"], fit_rows=len(fit_idx), provider=str(provider_path),
                            provider_sha256=sha(provider_path), fit_ids_sha256=ids_sha(provider["fit_ids"]),
                            fit_indices_sha256=array_sha(fit_idx), fit_x_sha256=array_sha(provider["fit_x"]),
                            parent_path=str(packet_path), parent_sha256=sha(packet_path), parent_array_sha256=array_sha(parent),
                            raw_roles=rawproofs, nested_roles=nestedproofs, row_coverage_once=True,
                            complete_calibrated_oof=True, calibration_teacher_excludes_heldout_rows=True))
    if used != set(jobpaths):
        raise ValueError("Not all 378 required jobs are used exactly once by strict nested roles")
    verify_sources(session)
    gatepath = root / "DATA_OUTPUT_GATE.json"
    gate = dict(schema="strict_W07_inner_data_output_gate_v1", passed=True, session_path=str(sessionpath),
                session_sha256=sha(sessionpath), sources=session["sources"], dataset_sha256=session["dataset_sha256"],
                required_job_count=REQUIRED_JOB_COUNT, completed_job_count=len(completed), folds=outputs,
                labels_read_by_assembler=False, outer_metrics_read=False, scientific_recipe=session["scientific_recipe"],
                raw_and_calibration_teacher_exclude_heldout=True, Iron_preserved=True)
    _save_equal_json(gatepath, gate)
    readypath = root / "READY.json"
    ready = dict(schema="strict_calibrated_W07_inner_cache_ready_v1", status="READY", sources=session["sources"],
                 session_path=str(sessionpath), session_sha256=sha(sessionpath), required_job_count=REQUIRED_JOB_COUNT,
                 completed_job_count=len(completed), all_required_jobs_complete=True, blind_artifact_gate_passed=True,
                 data_output_gate_path=str(gatepath), data_output_gate_sha256=sha(gatepath), inner_only=True,
                 head_READY=False, new_head_optimizer_started=False, outer_metrics_read=False)
    _save_equal_json(readypath, ready)
    for output in outputs:
        metadata = dict(output, schema="strict_calibrated_W07_OOF_v1", sources=session["sources"],
                        ready_path=str(readypath), ready_sha256=sha(readypath),
                        data_output_gate_path=str(gatepath), data_output_gate_sha256=sha(gatepath),
                        calibration_truth_used=False, nested_calibration_scope="Own raw FIT only; heldout raw query physically excluded")
        _save_equal_json(Path(output["parent_path"]).with_suffix(".json"), metadata)
    return dict(status="READY", ready_path=str(readypath), ready_sha256=sha(readypath),
                data_output_gate_path=str(gatepath), data_output_gate_sha256=sha(gatepath),
                folds=3, completed_job_count=len(completed), head_READY=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("session", type=Path)
    args = parser.parse_args()
    result = assemble(args.session)
    print({key: value for key, value in result.items() if key != "folds"})
