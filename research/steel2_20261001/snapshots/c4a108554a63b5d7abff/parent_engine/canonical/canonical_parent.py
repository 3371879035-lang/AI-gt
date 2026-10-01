"""Cold fold-local T2 with the restored seven-network historical lineage.

Fixed archived epochs are historical hyperparameters, not a fresh holdout claim.
No fitted full-data model or cached query prediction is loaded during fitting.
"""
from pathlib import Path
import hashlib, importlib.util, json, os, sys
import numpy as np

HERE = Path(__file__).resolve().parent
KIND = "canonical_fixed_T2_seven_network_v1"
LEGACY_KIND = "retrained_T2"

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

def load_file(name, path):
    path = Path(path).resolve()
    if name in sys.modules:
        if Path(sys.modules[name].__file__).resolve() != path:
            raise RuntimeError("Use a fresh process for each source origin")
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module

base = load_file("_canonical_bundle_engine", HERE / "legacy_parent_protocol.py")

def source_contract():
    root = HERE / "canonical_source"
    manifest = json.loads((root / "SOURCE_MANIFEST.json").read_text("utf-8"))
    for name, expected in manifest.items():
        if digest(root / name) != expected:
            raise ValueError("Canonical source hash mismatch: " + name)
    return root, manifest

def recipe_hash(kind, protocol):
    if kind != KIND:
        raise ValueError("Canonical engine cannot silently substitute a legacy parent")
    root, manifest = source_contract()
    epochs = json.loads((root / "source/expert_training_decisions.json").read_text("utf-8"))
    lineage = json.loads((root / "source/baseline_lineage.json").read_text("utf-8"))
    return fingerprint({"kind": kind, "source": manifest, "implementation": digest(__file__),
                        "bundle_engine": digest(HERE / "legacy_parent_protocol.py"),
                        "epochs": epochs, "lineage": lineage,
                        "formula": "P=round10(.5*M+.25*E927_upstream+.25*E928);B=2*P-.5*(E927+E928);Time=.5*B+.5*mean(six experts)",
                        "hyperparameters_historically_selected": True})

def build_parent(train_idx, valid_idx, kind=KIND, data_dir=None, return_metadata=False):
    if kind != KIND:
        raise ValueError("Unsupported canonical parent kind")
    data_dir = Path(data_dir)
    x, y, ids, names, protocol = base.load_dataset(data_dir)
    tr, va = np.asarray(train_idx, np.int64), np.asarray(valid_idx, np.int64)
    base._check_indices(tr, va, len(x))
    source, _ = source_contract()
    identity = fingerprint({"fit": tr.tolist(), "query": va.tolist(),
                            "dataset": protocol["dataset_sha256"],
                            "recipe": recipe_hash(kind, protocol)})
    fitdir = data_dir / "canonical_fits" / identity[:24]
    meta_path, pred_path = fitdir / "FIT.json", fitdir / "prediction.npy"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text("utf-8"))
        if meta["identity"] != identity or digest(pred_path) != meta["prediction_sha256"]:
            raise ValueError("Canonical fit cache mismatch")
        pred = np.load(pred_path, allow_pickle=False)
        return (pred, meta) if return_metadata else pred
    fitdir.mkdir(parents=True, exist_ok=True)
    lock = fitdir / "FITTING.lock"
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(fd, str(os.getpid()).encode()); os.close(fd)
    try:
        import time, pandas as pd, torch, joblib
        from threadpoolctl import threadpool_limits
        started = time.monotonic()
        runtime = load_file("_canonical_t2_runtime", source / "runtime.py")
        v20, learners, dist = runtime.load_sources()
        assert names.tolist() == runtime.FEATURES
        # y is indexed only at tr. The inference frame has no target fields.
        training = pd.DataFrame(x[tr], columns=names.tolist())
        training.insert(0, "sample_id", ids[tr])
        training[["tap_iron", "tap_time_len"]] = y[tr]
        query = pd.DataFrame(x[va], columns=names.tolist())
        query.insert(0, "sample_id", ids[va])
        models = fitdir / "models"; models.mkdir(exist_ok=True)
        with threadpool_limits(limits=1):
            fitted = v20.V20Y().fit(training)
            joblib.dump(fitted, models / "v20y.joblib", compress=3)
            rec = json.loads((source / "source/mdv2_recipe.json").read_text("utf-8"))
            # Use a training-only feature probe when rebuilding MDV2 parameters.
            _, md_meta = learners.fit_predict(rec["recipe"], x[tr], y[tr], x[tr][:4],
                                             seed=rec["seed"], feature_names=names.tolist())
            rep, tf = learners._EXPORT_PREPROCESSING
            joint, tm = learners._EXPORT_TEACHER_MODELS
            joblib.dump((rep, tf, joint, tm), models / "mdv2_preprocessing_teacher.joblib", compress=3)
            torch.save(learners._EXPORT_NEURAL, models / "mdv2_net.pt")
            (models / "mdv2_bounds.json").write_text(json.dumps({"lower":(y[tr].min(0)*.2).tolist(),
                "upper":(y[tr].max(0)*5).tolist()}), encoding="utf-8")
            p = dist.validate_recipe(json.loads((source / "source/product/recipe.json").read_text("utf-8")))
            positions = [names.tolist().index(name) for name in p["input_features"]]
            expert_x = x[tr][:, positions]
            epochs = json.loads((source / "source/expert_training_decisions.json").read_text("utf-8"))["epochs"]
            lineage = json.loads((source / "source/baseline_lineage.json").read_text("utf-8"))
            decisions = [(s, int(epochs[str(s)]), False) for s in runtime.SEEDS]
            decisions.append((260927, int(lineage["upstream_260927_epochs"]), True))
            for seed, n_epochs, upstream in decisions:
                infer, _ = dist._stage(expert_x, y[tr], [1], p, seed, epochs=n_epochs)
                closure = dict(zip(infer.__code__.co_freevars, [c.cell_contents for c in infer.__closure__]))
                name = ("upstream_" if upstream else "") + "expert_" + str(seed) + ".pt"
                torch.save({"state_dict":closure["model"].state_dict(), "recipe":p, "seed":seed,
                    "cols":[1], "center":expert_x.mean(0).tolist(),
                    "scale":np.where(expert_x.std(0)>1e-8,expert_x.std(0),1.).tolist(),
                    "selected_epochs":n_epochs}, models / name)
            runtime.seal_models(models)
            prediction = runtime.predict_frame(query, models=models)
        np.save(pred_path, prediction, allow_pickle=False)
        meta = {"kind":KIND, "identity":identity, "prediction_sha256":digest(pred_path),
                "models_manifest_sha256":digest(models / "ARTIFACT_MANIFEST.json"),
                "train_rows":len(tr), "eval_rows":len(va), "fit_labels_only":True,
                "query_target_fields":False, "fitted_full_data_model_loaded":False,
                "canonical_seven_network_lineage":True,
                "archived_fixed_epochs":decisions, "mdv2_epochs":md_meta["actual_epochs"],
                "hyperparameter_selection_scope":"Archived decisions from historically reused training data; not a new independent holdout",
                "official_score":None, "runtime_seconds":time.monotonic()-started}
        meta_path.write_text(json.dumps(meta,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
        print(json.dumps({"canonical_fit":identity[:24],"fit_rows":len(tr),"query_rows":len(va),"seconds":meta["runtime_seconds"]}),flush=True)
        return (prediction,meta) if return_metadata else prediction
    finally:
        lock.unlink(missing_ok=True)

def get_parent_bundle(fold, build=False, data_dir=None, allow_confirmation=False):
    # Reuse the already tested independent A/B + outer OOF construction only.
    # Its fitting function and identity are replaced explicitly; old caches stay intact.
    base.build_parent = build_parent
    base.parent_recipe_hash = recipe_hash
    return base.get_parent_bundle(fold,kind=KIND,build=build,data_dir=Path(data_dir),
                                  allow_confirmation=allow_confirmation)
