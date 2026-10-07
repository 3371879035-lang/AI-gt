"""Blind-capsule bridge to the unchanged complete seven-network canonical engine.

Importing or checking roles never fits. ``build`` is for one isolated worker and
may fit only its supplied FIT rows; all other target slots are NaN sentinels.
"""
from pathlib import Path
import ast
import copy
import hashlib
import importlib.util
import json
import sys

import numpy as np

CAPSULE_FIELDS = frozenset((
    "fit_x", "fit_y", "fit_ids", "fit_idx", "query_x", "query_ids", "query_idx", "names"
))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _json_write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".capsule.partial")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _indices(value, count, name):
    value = np.asarray(value)
    if value.dtype.kind not in "iu" or value.ndim != 1 or not len(value):
        raise ValueError(name + " requires a nonempty integer index vector")
    value = value.astype(np.int64, copy=True)
    if len(np.unique(value)) != len(value) or np.any(value < 0) or np.any(value >= count):
        raise ValueError(name + " indices are duplicated or outside global rows")
    return value


def safe_dataset(capsule, protocol, dataset_sha256):
    """Reconstruct global positions without materializing any non-FIT truth."""
    if set(capsule) != CAPSULE_FIELDS:
        raise ValueError("Blind canonical capsule must contain exactly the eight approved fields")
    if protocol.get("dataset_sha256") != dataset_sha256:
        raise ValueError("Dataset identity differs from the approved session")
    rows = protocol.get("rows")
    if isinstance(rows, bool) or not isinstance(rows, int) or rows < 1:
        raise ValueError("Protocol global row count is invalid")
    names = np.asarray(capsule["names"])
    if names.ndim != 1 or names.dtype.kind not in "US" or names.tolist() != protocol["feature_names"]:
        raise ValueError("Canonical feature names/order differ from protocol")
    if len(set(names.tolist())) != len(names):
        raise ValueError("Duplicate feature names")
    fit = _indices(capsule["fit_idx"], rows, "FIT")
    query = _indices(capsule["query_idx"], rows, "query")
    if np.intersect1d(fit, query).size:
        raise ValueError("Canonical FIT/query global indices overlap")
    fx = np.asarray(capsule["fit_x"], dtype=np.float64)
    fy = np.asarray(capsule["fit_y"], dtype=np.float64)
    qx = np.asarray(capsule["query_x"], dtype=np.float64)
    if fx.shape != (len(fit), len(names)) or qx.shape != (len(query), len(names)) or fy.shape != (len(fit), 2):
        raise ValueError("Blind capsule feature/target shapes differ from roles")
    if not all(np.isfinite(a).all() for a in (fx, fy, qx)) or np.any(fy <= 0):
        raise ValueError("Supplied FIT targets and FIT/query features must be finite; FIT targets positive")
    fid, qid = np.asarray(capsule["fit_ids"]), np.asarray(capsule["query_ids"])
    if any(a.ndim != 1 or a.dtype.kind not in "US" for a in (fid, qid)):
        raise ValueError("Capsule sample IDs must be one-dimensional text")
    if len(fid) != len(fit) or len(qid) != len(query):
        raise ValueError("Capsule sample ID counts differ from roles")
    combined = np.concatenate((fid.astype(str), qid.astype(str)))
    if np.any(combined == "") or len(set(combined.tolist())) != len(combined):
        raise ValueError("Canonical FIT/query sample IDs overlap, repeat or are blank")
    x = np.full((rows, len(names)), np.nan, dtype=np.float64)
    y = np.full((rows, 2), np.nan, dtype=np.float64)
    width = max(1, max(map(len, combined.tolist())))
    ids = np.full(rows, "", dtype="U" + str(width))
    x[fit], x[query], y[fit] = fx, qx, fy
    ids[fit], ids[query] = fid, qid
    outside_fit = np.ones(rows, dtype=bool)
    outside_fit[fit] = False
    outside_context = outside_fit.copy()
    outside_context[query] = False
    if not np.isnan(y[outside_fit]).all() or not np.isnan(x[outside_context]).all():
        raise ValueError("Safe global array sentinels violated")
    return (x, y, ids, names.copy(), copy.deepcopy(protocol)), fit, query


def audit_build_parent_source(path):
    """Reject a changed engine that reads global target slots outside y[tr]."""
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "build_parent")
    parents = {child: node for node in ast.walk(fn) for child in ast.iter_child_nodes(node)}
    accesses = []
    for node in ast.walk(fn):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id == "y":
            parent = parents[node]
            if not (isinstance(parent, ast.Subscript) and parent.value is node
                    and isinstance(parent.slice, ast.Name) and parent.slice.id == "tr"):
                raise ValueError("Canonical build_parent target access must be y[tr] only")
            accesses.append(node.lineno)
    if not accesses:
        raise ValueError("Canonical build_parent target access contract disappeared")
    return {"all_target_accesses_are_y_tr": True, "target_access_count": len(accesses),
            "target_access_lines": sorted(accesses)}


def _verify_sources(snapshot, sources):
    if not isinstance(sources, dict) or not sources:
        raise ValueError("Frozen canonical source hashes required")
    snapshot = Path(snapshot).resolve()
    for name, digest in sources.items():
        relative = Path(name)
        target = (snapshot / relative).resolve()
        if relative.is_absolute() or not target.is_relative_to(snapshot) or sha(target) != digest:
            raise ValueError("Frozen canonical source changed: " + str(name))
    required = {"canonical_parent.py", "legacy_parent_protocol.py",
                "canonical_source/runtime.py", "canonical_source/SOURCE_MANIFEST.json"}
    normalized = {Path(name).as_posix() for name in sources}
    if not required.issubset(normalized):
        raise ValueError("Frozen canonical engine/runtime/manifest hashes missing")


def _load_engine(path):
    name = "_composed_blind_canonical_parent"
    path = Path(path).resolve()
    if name in sys.modules:
        engine = sys.modules[name]
        if Path(engine.__file__).resolve() != path:
            raise RuntimeError("Canonical capsules require a fresh process per source origin")
        return engine
    spec = importlib.util.spec_from_file_location(name, path)
    engine = importlib.util.module_from_spec(spec)
    sys.modules[name] = engine
    try:
        spec.loader.exec_module(engine)
    except Exception:
        sys.modules.pop(name, None)
        raise
    return engine


def build(job, session):
    """Build/cache one original canonical parent using only a pinned blind capsule.

    The caller owns RESULT.json. No official dataset or metric-truth path is read.
    Returned prediction.npz includes actual-baseline and six-expert components.
    """
    if job.get("kind") != "canonical":
        raise ValueError("Canonical capsule adapter received a different job kind")
    snapshot = Path(job["snapshot"]).resolve()
    sources = job["sources"]
    _verify_sources(snapshot, sources)
    capsule_path = Path(job["capsule"])
    if sha(capsule_path) != job["capsule_sha256"]:
        raise ValueError("Blind canonical capsule changed")
    with np.load(capsule_path, allow_pickle=False) as archive:
        if set(archive.files) != CAPSULE_FIELDS:
            raise ValueError("Unapproved capsule fields, including possible query targets")
        capsule = {key: archive[key].copy() for key in archive.files}
    dataset, fit, query = safe_dataset(capsule, session["protocol"], session["dataset_sha256"])
    target_audit = audit_build_parent_source(snapshot / "canonical_parent.py")
    cp = _load_engine(snapshot / "canonical_parent.py")
    cp.base._check_indices(fit, query, len(dataset[0]))
    recipe = cp.recipe_hash(cp.KIND, dataset[4])
    if recipe != job["recipe_sha256"] or recipe != session["canonical_recipe_sha256"]:
        raise ValueError("Original canonical recipe/epochs/lineage identity differs")
    identity = cp.fingerprint({"fit": fit.tolist(), "query": query.tolist(),
                               "dataset": dataset[4]["dataset_sha256"], "recipe": recipe})
    if identity != job["identity"]:
        raise ValueError("Canonical global role/recipe identity differs before any fit")
    out = Path(job["out"])
    out.mkdir(parents=True, exist_ok=True)
    cache_hit_before_build = (out / "canonical_fits" / identity[:24] / "FIT.json").exists()
    previous_loader = cp.base.load_dataset
    cp.base.load_dataset = lambda data_dir=None: dataset
    try:
        prediction, metadata = cp.build_parent(fit, query, kind=cp.KIND,
                                              data_dir=out, return_metadata=True)
    finally:
        cp.base.load_dataset = previous_loader
    fitdir = out / "canonical_fits" / identity[:24]
    metadata_path = fitdir / "FIT.json"
    manifest_path = fitdir / "models" / "ARTIFACT_MANIFEST.json"
    engine_prediction_path = fitdir / "prediction.npy"
    if (metadata["identity"] != identity or metadata["kind"] != cp.KIND
            or metadata["train_rows"] != len(fit) or metadata["eval_rows"] != len(query)
            or metadata.get("fit_labels_only") is not True
            or metadata.get("query_target_fields") is not False
            or metadata.get("fitted_full_data_model_loaded") is not False
            or metadata.get("canonical_seven_network_lineage") is not True
            or sha(engine_prediction_path) != metadata["prediction_sha256"]
            or sha(manifest_path) != metadata["models_manifest_sha256"]):
        raise ValueError("Canonical complete FIT metadata/artifact binding differs")
    runtime = cp.load_file("_canonical_t2_runtime", snapshot / "canonical_source" / "runtime.py")
    import pandas as pd
    frame = pd.DataFrame(capsule["query_x"], columns=capsule["names"].tolist())
    frame.insert(0, "sample_id", capsule["query_ids"])
    replay, parts = runtime.predict_frame(frame, models=fitdir / "models", return_parts=True)
    stored = np.load(engine_prediction_path, allow_pickle=False)
    if not np.array_equal(prediction, stored) or not np.array_equal(replay, stored):
        raise ValueError("Canonical saved complete seven-network forward differs")
    if replay.shape != (len(query), 2) or not np.isfinite(replay).all() or np.any(replay <= 0):
        raise ValueError("Invalid canonical saved query prediction")
    expert_times = np.asarray(parts["expert_times"])
    baseline_time = np.asarray(parts["actual_baseline_time"])
    if (expert_times.shape != (6, len(query)) or baseline_time.shape != (len(query),)
            or not np.isfinite(expert_times).all() or not np.isfinite(baseline_time).all()):
        raise ValueError("Complete canonical components differ from six-expert/baseline schema")
    prediction_path = out / "prediction.npz"
    np.savez_compressed(prediction_path, query_ids=capsule["query_ids"], query_idx=query,
                        prediction=replay, canonical_expert_times=expert_times,
                        canonical_actual_baseline_time=baseline_time)
    _verify_sources(snapshot, sources)
    model_metadata_path = out / "MODEL.json"
    report = dict(kind="blind_capsule_complete_canonical_parent", identity=identity,
                  fit_idx=fit.tolist(), query_idx=query.tolist(), capsule_sha256=job["capsule_sha256"],
                  dataset_sha256=session["dataset_sha256"], recipe_sha256=recipe,
                  source_hashes=sources, fit_rows=len(fit), query_rows=len(query),
                  non_FIT_targets_are_NaN=True, unavailable_features_are_NaN=True,
                  query_labels_physically_absent=True, original_build_parent_unchanged=True,
                  target_access_source_audit=target_audit, canonical_seven_network_lineage=True,
                  metadata_sha256=sha(metadata_path), manifest_sha256=sha(manifest_path),
                  engine_prediction_sha256=sha(engine_prediction_path),
                  prediction_sha256=sha(prediction_path), saved_forward_exact=True,
                  role_gate_only=False, training_started=not cache_hit_before_build,
                  complete_canonical_cache_reused=cache_hit_before_build,
                  historical_fixed_epochs=True, scientific_generalization_claim=False)
    _json_write(model_metadata_path, report)
    return dict(job_id=job["id"], kind="canonical", canonical_identity=identity,
                metadata_path=str(metadata_path), metadata_sha256=sha(metadata_path),
                manifest_path=str(manifest_path), manifest_sha256=sha(manifest_path),
                models_path=str(fitdir / "models"), model_metadata_path=str(model_metadata_path),
                model_metadata_sha256=sha(model_metadata_path), prediction_path=str(prediction_path),
                prediction_sha256=sha(prediction_path), engine_prediction_path=str(engine_prediction_path),
                engine_prediction_sha256=sha(engine_prediction_path), saved_forward_exact=True,
                source_hashes=sources, complete_canonical_cache_reused=cache_hit_before_build,
                new_training_started=not cache_hit_before_build, non_FIT_targets_are_NaN=True,
                query_labels_physically_absent=True, original_build_parent_unchanged=True)
