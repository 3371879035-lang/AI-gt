"""Strict fold-local parent interfaces. Importing this module never fits a model.

research_reference is a new spline model, not T2. retrained_T2 reconstructs the
Time recipe from original source; equality to historical frozen outputs is not
claimed. Its Iron column is V20Y research reference, not submitted champion Iron.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
EXPERT_SEEDS = (260927, 260928, 260931, 260932, 260933, 260934)
REFERENCE_RECIPE = {"family": "spline_log_ridge", "n_knots": 5, "degree": 3, "ridge_alpha": 1., "target_scope": "both"}
V16_RECIPE = {"family": "historical_v16_components", "time": {"class": "PSplineTime", "centers": 17, "alpha": 10., "pair_alpha": 1.}, "iron": {"class": "IMQJointBasis", "gamma": .5, "centers": 13, "alpha": .3, "qlo": .04, "qhi": .96, "pair": ["fuel_rate", "all_quality"]}, "is_complete_V16": False, "is_T2": False}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def load_dataset(data_dir=DATA):
    data_dir = Path(data_dir)
    protocol = json.loads((data_dir / "protocol.json").read_text("utf-8"))
    if sha(data_dir / "dataset.npz") != protocol["dataset_sha256"]:
        raise ValueError("Frozen dataset hash mismatch")
    with np.load(data_dir / "dataset.npz", allow_pickle=False) as a:
        x, y, ids, names = (a[k].copy() for k in ("X", "y", "ids", "names"))
    if len(set(ids.tolist())) != len(ids) or y.shape != (len(x), 2) or names.tolist() != protocol["feature_names"]:
        raise ValueError("Dataset schema mismatch")
    return x, y, ids, names, protocol


def get_split(protocol, fold, allow_confirmation=False):
    split = protocol["splits"][fold]
    if split["role"] == "confirmation" and not allow_confirmation:
        raise PermissionError("Confirmation requires explicitly frozen finalist authorization")
    tr, va = np.asarray(split["train"], np.int64), np.asarray(split["valid"], np.int64)
    _check_indices(tr, va, protocol["rows"])
    return tr, va


def _check_indices(tr, va, n):
    for ix in (tr, va):
        if ix.ndim != 1 or not len(ix) or len(set(ix.tolist())) != len(ix) or (ix < 0).any() or (ix >= n).any():
            raise ValueError("Invalid indices")
    if np.intersect1d(tr, va).size:
        raise ValueError("Parent fit/evaluation overlap")


class ResearchReference:
    """Independent fixed spline/Ridge reference. Preprocessing sees fit rows only."""
    def fit(self, x, y):
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import SplineTransformer, StandardScaler
        from sklearn.linear_model import Ridge
        x, y = np.asarray(x, float), np.asarray(y, float)
        if y.shape != (len(x), 2) or len(x) < 6 or not np.isfinite(x).all() or not np.isfinite(y).all() or (y <= 0).any():
            raise ValueError("Invalid reference fit data")
        self.model = make_pipeline(SplineTransformer(n_knots=5, degree=3, include_bias=False, knots="quantile", extrapolation="linear"), StandardScaler(), Ridge(alpha=1.))
        self.model.fit(x, np.log(y))
        return self

    def predict(self, x):
        prediction = np.exp(self.model.predict(np.asarray(x, float)))
        if not np.isfinite(prediction).all() or (prediction <= 0).any():
            raise FloatingPointError("Invalid reference prediction")
        return prediction


def fit_reference(train_X, train_y, names=None):
    return ResearchReference().fit(train_X, train_y)


class V16Reference:
    """Known pressure spline + IMQ component recipe; no prior fitted weights."""
    def __init__(self, data_dir=DATA):
        self.data_dir = Path(data_dir)

    def fit(self, x, y):
        import pandas as pd
        from threadpoolctl import threadpool_limits
        _, _, _, names, protocol = load_dataset(self.data_dir)
        source = _verify_parent_sources(protocol, self.data_dir)
        vdir = source / "work/v20y_final_20260926"
        if str(vdir) not in sys.path:
            sys.path.insert(0, str(vdir))
        for name in ("core", "additive", "v16_pipeline"):
            _load_source(name, vdir / (name + ".py"))
        module = sys.modules["v16_pipeline"]
        self.names = names.tolist()
        y = np.asarray(y, float)
        frame = pd.DataFrame(np.asarray(x, float), columns=self.names)
        if y.shape != (len(frame), 2) or not np.isfinite(y).all() or (y <= 0).any():
            raise ValueError("Invalid V16 component fit targets")
        with threadpool_limits(limits=1):
            self.joint = module.IMQJointBasis().fit(frame, np.log(y))
            self.time = module.PSplineTime().fit(frame, np.log(y[:, 1]))
        return self

    def predict(self, x):
        import pandas as pd
        frame = pd.DataFrame(np.asarray(x, float), columns=self.names)
        joint = self.joint.predict(frame)
        log_time = self.time.predict_log(frame)
        pred = np.exp(np.column_stack((joint[:, 0] - .35 * joint[:, 1] + .35 * log_time, log_time)))
        if not np.isfinite(pred).all() or (pred <= 0).any():
            raise FloatingPointError("Invalid V16 component reference prediction")
        return pred


def fit_v16_reference(train_X, train_y, data_dir=DATA):
    return V16Reference(data_dir=data_dir).fit(train_X, train_y)


def parent_recipe_hash(kind, protocol):
    recipes = {"research_reference": REFERENCE_RECIPE, "v16_reference": V16_RECIPE,
               "retrained_T2": {"formula_time": ".5*(.75*V20Y_time+.25*MDV2_residual_raw_time)+.5*mean(six_product_time)", "expert_seeds": EXPERT_SEEDS}}
    if kind not in recipes:
        raise ValueError("Unknown parent kind")
    return fingerprint({"kind": kind, "recipe": recipes[kind], "implementation": sha(__file__),
                        "sources": protocol["parent_source_hashes"] if kind != "research_reference" else {}})


def _load_source(name, path):
    if name in sys.modules:
        if Path(sys.modules[name].__file__).resolve() != Path(path).resolve():
            raise RuntimeError(f"Source module collision: {name}; use a fresh worker process")
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _verify_parent_sources(protocol, data_dir):
    root = Path(data_dir) / "parent_source"
    for relative, expected in protocol["parent_source_hashes"].items():
        if sha(root / relative) != expected:
            raise ValueError("Frozen parent source mismatch: " + relative)
    return root


def fit_t2_indices(train_idx, valid_idx, data_dir=DATA):
    """Cold Time-recipe-equivalent fit, only train_idx labels. Returns (pred, meta).

    Use separate processes for concurrent fits: historical torch code changes
    process-global RNG. Includes all six Product experts, not an Anchor stand-in.
    """
    import pandas as pd
    from threadpoolctl import threadpool_limits
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    x, y, ids, names, protocol = load_dataset(data_dir)
    tr, va = np.asarray(train_idx, np.int64), np.asarray(valid_idx, np.int64)
    _check_indices(tr, va, len(x))
    source = _verify_parent_sources(protocol, data_dir)
    vdir = source / "work/v20y_final_20260926"
    if str(vdir) not in sys.path:
        sys.path.insert(0, str(vdir))
    for name in ("core", "additive", "v16_pipeline", "v17_pipeline", "v20y_model"):
        _load_source(name, vdir / (name + ".py"))
    v20 = sys.modules["v20y_model"]
    learners = _load_source("_overnight0930_mdv2", source / "work/massdream_rrsi_v2_20260926/learners.py")
    distribution = _load_source("_overnight0930_product", source / "product/distribution.py")
    md_record = json.loads((source / "mdv2_recipe_provenance.json").read_text("utf-8"))
    md_recipe, md_seed = md_record["recipe"], md_record["seed"]
    recipe = json.loads((source / "product/recipe.json").read_text("utf-8"))
    training = pd.DataFrame(x[tr], columns=names.tolist())
    training.insert(0, "sample_id", ids[tr])
    training[["tap_iron", "tap_time_len"]] = y[tr]
    evaluation = pd.DataFrame(x[va], columns=names.tolist())
    evaluation.insert(0, "sample_id", ids[va])
    started = time.perf_counter()
    with threadpool_limits(limits=1):
        v20_start = time.perf_counter()
        model = v20.V20Y().fit(training)
        base = model.predict(evaluation)
        v20_seconds = time.perf_counter() - v20_start
        residual, residual_meta = learners.fit_predict(md_recipe, x[tr], y[tr], x[va], seed=md_seed, feature_names=names.tolist())
        mdv2_time = .75 * base[:, 1] + .25 * residual[:, 1]
        experts, expert_meta = [], []
        for seed in EXPERT_SEEDS:
            pred, meta = distribution.fit_predict(recipe, x[tr], y[tr], x[va], seed=seed, feature_names=names.tolist())
            experts.append(pred[:, 1])
            expert_meta.append({"seed": seed, "selected_epochs": meta["selected_epochs"]})
        output = base.copy()
        output[:, 1] = .5 * mdv2_time + .5 * np.mean(experts, axis=0)
    meta = {"kind": "retrained_T2", "time_recipe_equivalent": True, "frozen_prediction_equality_verified": False,
            "iron_recipe_equivalent": False, "iron_reference": "fold-local V20Y, not frozen champion Iron",
            "formula_time": ".5*(.75*V20Y_time+.25*MDV2_residual_raw_time)+.5*mean(six_product_time)",
            "time_source_recipe": md_recipe, "mdv2_seed": md_seed, "product_recipe": recipe,
            "expert_meta": expert_meta, "residual_runtime_seconds": residual_meta["runtime_seconds"],
            "V20Y_runtime_seconds": v20_seconds, "runtime_seconds": time.perf_counter() - started,
            "train_rows": len(tr), "eval_rows": len(va), "source_hashes": protocol["parent_source_hashes"]}
    if not np.isfinite(output).all() or (output <= 0).any():
        raise FloatingPointError("Invalid retrained T2 parent")
    return output, meta


def build_parent(train_idx, valid_idx, kind="research_reference", data_dir=DATA, return_metadata=False):
    x, y, _, _, _ = load_dataset(data_dir)
    tr, va = np.asarray(train_idx, np.int64), np.asarray(valid_idx, np.int64)
    _check_indices(tr, va, len(x))
    if kind == "research_reference":
        pred = fit_reference(x[tr], y[tr]).predict(x[va])
        meta = {"kind": kind, "recipe": REFERENCE_RECIPE, "is_T2": False}
    elif kind == "v16_reference":
        pred = fit_v16_reference(x[tr], y[tr], data_dir=data_dir).predict(x[va])
        meta = {"kind": kind, "recipe": V16_RECIPE, "is_T2": False}
    elif kind == "retrained_T2":
        pred, meta = fit_t2_indices(tr, va, data_dir=data_dir)
    else:
        raise ValueError("Unsupported parent kind")
    return (pred, meta) if return_metadata else pred


def get_parent_bundle(fold, kind="research_reference", build=False, data_dir=DATA, allow_confirmation=False):
    """Nested parent cache with fully isolated early-stop teacher labels.

    All *_idx entries are global dataset row indices. OOF arrays follow matching
    *_idx order. selection_train_oof uses labels ONLY selection_train_idx.
    """
    from sklearn.model_selection import KFold, train_test_split
    from threadpoolctl import threadpool_limits
    data_dir = Path(data_dir)
    x, _, _, _, protocol = load_dataset(data_dir)
    tr, va = get_split(protocol, fold, allow_confirmation=allow_confirmation)
    sa, sb = train_test_split(tr, test_size=protocol["selection_fraction"], random_state=protocol["selection_seed"])
    recipe_hash = parent_recipe_hash(kind, protocol)
    identity_contract = {"kind": kind, "parent_recipe_hash": recipe_hash, "fold": fold, "dataset_sha256": protocol["dataset_sha256"], "protocol_sha256": sha(data_dir / "protocol.json"), "implementation_sha256": sha(__file__), "reference_recipe": REFERENCE_RECIPE,
                         "train_idx": tr.tolist(), "valid_idx": va.tolist(), "selection_train_idx": sa.tolist(), "selection_valid_idx": sb.tolist()}
    identity = fingerprint(identity_contract)
    directory = data_dir / "parents" / kind / fold / identity[:20]
    npz_path, meta_path = directory / "predictions.npz", directory / "metadata.json"
    if meta_path.exists():
        metadata = json.loads(meta_path.read_text("utf-8"))
        if metadata["identity"] != identity or sha(npz_path) != metadata["prediction_sha256"]:
            raise ValueError("Parent cache identity/hash mismatch")
        with np.load(npz_path, allow_pickle=False) as a:
            bundle = {key: a[key].copy() for key in a.files}
        bundle["metadata"] = metadata
        return bundle
    if not build:
        raise FileNotFoundError(f"Parent bundle not prepared: {kind}/{fold}/{identity[:20]}")
    directory.mkdir(parents=True, exist_ok=True)
    lock = directory / "BUILDING.lock"
    try:
        handle = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as e:
        raise RuntimeError("Parent bundle is already building; do not start a duplicate") from e
    os.write(handle, json.dumps({"pid": os.getpid(), "started": time.time()}).encode())
    os.close(handle)
    trace, started = [], time.perf_counter()
    def predict(fit, evaluation, stage):
        prediction, detail = build_parent(fit, evaluation, kind=kind, data_dir=data_dir, return_metadata=True)
        trace.append({"stage": stage, "fit_idx": fit.tolist(), "eval_idx": evaluation.tolist(), "detail": detail})
        return prediction
    def oof(rows, label):
        out, coverage = np.full((len(rows), 2), np.nan), np.zeros(len(rows), np.int64)
        for j, (a, b) in enumerate(KFold(protocol["parent_oof_splits"], shuffle=True, random_state=protocol["parent_oof_seed"]).split(rows)):
            out[b] = predict(rows[a], rows[b], f"{label}/inner{j}")
            coverage[b] += 1
        if not (coverage == 1).all() or not np.isfinite(out).all():
            raise AssertionError("Incomplete parent OOF")
        return out
    try:
        with threadpool_limits(limits=1):
            bundle = {"train_idx": tr, "valid_idx": va, "selection_train_idx": sa, "selection_valid_idx": sb,
                      "selection_train_oof": oof(sa, "selection_train_oof"),
                      "selection_valid_pred": predict(sa, sb, "selection_valid"),
                      "train_oof": oof(tr, "outer_train_oof"), "valid_pred": predict(tr, va, "outer_valid")}
        for k in ("selection_train_oof", "selection_valid_pred", "train_oof", "valid_pred"):
            if not np.isfinite(bundle[k]).all() or (bundle[k] <= 0).any():
                raise AssertionError("Invalid cached parent predictions")
        np.savez_compressed(npz_path, **bundle)
        metadata = {"identity": identity, "parent_recipe_hash": recipe_hash, "contract": identity_contract, "prediction_sha256": sha(npz_path), "kind": kind,
                    "official_score": None, "historical_frozen_equality_claimed": False, "fit_count": len(trace),
                    "fit_trace": trace, "runtime_seconds": time.perf_counter() - started,
                    "selection_parent_recipe_matches_outer_parent": True, "selection_B_labels_enter_selection_A_parent": False}
        meta_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        bundle["metadata"] = metadata
        return bundle
    finally:
        lock.unlink(missing_ok=True)
