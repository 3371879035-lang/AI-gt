"""Freeze official training inputs and historically reused splits, without model fitting."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, train_test_split

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DATA = HERE / "data"
NAMES = ["air_volume", "cold_air_press", "hot_air_press", "oxygen", "hot_air_temp", "coal_rate", "humidity", "gas_rate", "furnace_top_press", "upper_press_diff", "lower_press_diff", "total_press_diff", "air_press_ratio", "furnace_top_temp_avg", "air_speed", "furnace_throat_temp", "pig", "all_quality", "consumption", "fuel_rate", "coke_rate", "spout_no"]
TARGETS = ["tap_iron", "tap_time_len"]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def frozen_copy(source, target):
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if sha(source) != sha(target):
            raise ValueError(f"Frozen source already differs: {target}")
    else:
        shutil.copyfile(source, target)
    return sha(target)


def prepare(destination=DATA):
    destination = Path(destination)
    source_data = REPO / "repro_repo/work/v20y_final_20260926/data"
    source_hashes = {}
    for name in ["train_samples.csv", "train_features.csv"]:
        source_hashes[name] = frozen_copy(source_data / name, destination / "raw" / name)
    samples = pd.read_csv(destination / "raw/train_samples.csv")
    features = pd.read_csv(destination / "raw/train_features.csv")
    if not samples.sample_id.is_unique or not features.sample_id.is_unique:
        raise ValueError("Training IDs must be unique")
    if set(samples.sample_id) != set(features.sample_id):
        raise ValueError("Training sample/feature IDs differ")
    merged = samples.merge(features, on="sample_id", how="left", sort=False, validate="one_to_one")
    if merged.sample_id.tolist() != samples.sample_id.tolist():
        raise ValueError("Merge changed canonical order")
    x = merged[NAMES].to_numpy(dtype=np.float64)
    y = merged[TARGETS].to_numpy(dtype=np.float64)
    ids = np.asarray(merged.sample_id.astype(str).tolist(), dtype="U")
    if not np.isfinite(x).all() or not np.isfinite(y).all() or (y <= 0).any():
        raise ValueError("Invalid official training values")

    dev, confirmation = train_test_split(np.arange(len(x)), test_size=.25, random_state=26092631)
    splits = {}
    for i, (tr, va) in enumerate(KFold(3, shuffle=True, random_state=26092641).split(dev)):
        splits[f"dev{i}"] = {"train": dev[tr].tolist(), "valid": dev[va].tolist(), "role": "development", "historically_reused": True}
    splits["confirmation"] = {"train": dev.tolist(), "valid": confirmation.tolist(), "role": "confirmation", "historically_reused": True}
    old_evidence = {}
    for fold in ("dev0", "dev1"):
        old = REPO / "repro_repo/work/agent_dream_20260927_v4/evidence/r19b" / fold / "PROTOCOL.json"
        record = json.loads(old.read_text(encoding="utf-8"))
        for key in ("train", "valid"):
            if record["fold"][key] != splits[fold][key]:
                raise ValueError(f"Historical {fold} {key} row order differs")
        old_evidence[str(old.relative_to(REPO))] = sha(old)

    snapshots = {}
    for name in ("core.py", "additive.py", "v16_pipeline.py", "v17_pipeline.py", "v20y_model.py"):
        relative = Path("work/v20y_final_20260926") / name
        snapshots[str(relative).replace("\\", "/")] = frozen_copy(REPO / "repro_repo" / relative, destination / "parent_source" / relative)
    relative = Path("work/massdream_rrsi_v2_20260926/learners.py")
    snapshots[str(relative).replace("\\", "/")] = frozen_copy(REPO / "repro_repo" / relative, destination / "parent_source" / relative)
    for name in ("distribution.py", "recipe.json"):
        relative = Path("product") / name
        snapshots[str(relative).replace("\\", "/")] = frozen_copy(REPO / "T2_code_submission/code" / name, destination / "parent_source" / relative)
    relative = Path("mdv2_recipe_provenance.json")
    snapshots[str(relative)] = frozen_copy(REPO / "repro_repo/work/massdream_rrsi_v2_20260926/submissions/MDV2_TimeResidual_20260926/CANDIDATE.json", destination / "parent_source" / relative)

    dataset = destination / "dataset.npz"
    arrays = dict(X=x, y=y, ids=ids, names=np.asarray(NAMES, dtype="U"), target_names=np.asarray(TARGETS, dtype="U"))
    if dataset.exists():
        with np.load(dataset, allow_pickle=False) as existing:
            for k, v in arrays.items():
                if not np.array_equal(existing[k], v):
                    raise ValueError(f"Frozen dataset differs: {k}")
    else:
        np.savez_compressed(dataset, **arrays)
    protocol = {
        "schema": "overnight_20260930_training_protocol_v1",
        "rows": len(x), "feature_names": NAMES, "target_names": TARGETS,
        "source_data": str(source_data), "source_hashes": source_hashes,
        "dataset_sha256": sha(dataset), "historical_split_evidence": old_evidence,
        "splits": splits, "folds": [dict(fold=k, **v) for k, v in splits.items()],
        "parent_source_hashes": snapshots,
        "target_units": {"tap_iron": "official original unit; no conversion", "tap_time_len": "official original unit; no conversion"},
        "metrics": {"wmape": "sum(abs(y-p))/sum(abs(y)); ratio, not percent", "score": "100-50*(wmape_iron+wmape_time)", "time_score_delta": "50*(parent_wmape_time-candidate_wmape_time)"},
        "selection_seed": 2026093001, "selection_fraction": .2, "parent_oof_seed": 2026093002, "parent_oof_splits": 3,
        "confirmation_policy": "Reuse fixed 689 historical confirmation rows only after freezing finalist recipes and seeds. These data have been seen by prior research: NOT pristine holdout. Confirmation labels must not drive further changes this session.",
        "development_limit": "dev0/dev1/dev2 have been repeatedly used in past research. Same-fold paired gains are research evidence only; official scores are not selection labels.",
        "data_boundary": "Only these two official training CSVs. No competition test files, IDs as predictors, external data or official feedback labels.",
        "comparison_policy": "A child and its parent must share IDs, fold, source hashes, units, and training-side OOF recipe. Never compare a local score with an official receipt.",
        "reference_kind": "research_reference", "reference_is_T2": False,
        "retrained_T2_scope": "Time recipe equivalent cold training, NOT frozen-output equality. Iron is V20Y fold-local reference, NOT the frozen submitted champion Iron.",
    }
    path = destination / "protocol.json"
    if path.exists():
        if json.loads(path.read_text("utf-8")) != protocol:
            raise ValueError("Frozen protocol differs; use a new version directory")
    else:
        path.write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return protocol


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--reference", action="store_true")
    args = p.parse_args()
    protocol = prepare()
    print(json.dumps({"rows": protocol["rows"], "dataset_sha256": protocol["dataset_sha256"], "folds": {k: [len(v["train"]), len(v["valid"])] for k, v in protocol["splits"].items()}}))
    if args.reference:
        from parent_protocol import get_parent_bundle
        for fold in ("dev0", "dev1", "dev2"):
            bundle = get_parent_bundle(fold, kind="research_reference", build=True)
            print(fold, bundle["metadata"]["identity"], flush=True)
