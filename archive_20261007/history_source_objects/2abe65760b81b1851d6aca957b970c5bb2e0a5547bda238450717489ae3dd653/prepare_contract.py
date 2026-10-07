"""Freeze training-only sensitivity splits, not new independent validation."""
from pathlib import Path
import csv
import hashlib
import json

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / "work/v20y_final_20260926/data"
OUTPUT = HERE / "EVAL_CONTRACT.json"
SPLIT_SEED = 2026092713
SIZE_SEED = 2026092714


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    with (DATA / "train_samples.csv").open(encoding="utf8", newline="") as stream:
        samples = list(csv.DictReader(stream))
    with (DATA / "train_features.csv").open(encoding="utf8", newline="") as stream:
        reader = csv.DictReader(stream)
        feature_names = reader.fieldnames
        features = list(reader)
    ids = [s["sample_id"] for s in samples]
    assert len(ids) == len(set(ids)) == 2754
    feature_ids = [s["sample_id"] for s in features]
    assert len(feature_ids) == len(set(feature_ids)) == 2754 and set(feature_ids) == set(ids)
    numerical = [c for c in feature_names if c != "sample_id"]
    assert len(numerical) == 21
    spout = np.array([int(s["spout_no"]) for s in samples])
    assert dict(zip(*np.unique(spout, return_counts=True))) == {1: 1386, 2: 1368}
    rng = np.random.default_rng(SPLIT_SEED)
    parts = {int(k): np.array_split(rng.permutation(np.flatnonzero(spout == k)), 4)
             for k in np.unique(spout)}
    size_rng = np.random.default_rng(SIZE_SEED)
    folds = []
    for fold in range(4):
        valid = np.sort(np.concatenate([parts[k][fold] for k in sorted(parts)]))
        train = np.setdiff1d(np.arange(len(ids)), valid)
        count1 = round(1377 * int((spout[train] == 1).sum()) / len(train))
        small = np.sort(np.concatenate([
            size_rng.permutation(train[spout[train] == 1])[:count1],
            size_rng.permutation(train[spout[train] == 2])[:1377-count1],
        ]))
        assert len(small) == 1377 and np.isin(small, train).all()
        assert not np.intersect1d(train, valid).size
        folds.append(dict(id=f"sensitivity{fold}", train=train.tolist(), valid=valid.tolist(),
                          nested_small_train=small.tolist(),
                          train_n=len(train), valid_n=len(valid),
                          valid_spout_counts={str(k): int((spout[valid] == k).sum()) for k in sorted(parts)}))
    assert np.array_equal(np.sort(np.concatenate([f["valid"] for f in folds])), np.arange(2754))
    old = ROOT / "work/structural_dream_20260927_r09_verify/runs"
    old_hashes = {str((old / f / "PROTOCOL.json").relative_to(ROOT).as_posix()): sha(old / f / "PROTOCOL.json")
                  for f in ("dev0", "dev1", "dev2")}
    document = dict(
        schema_version=1, phase="evaluation_contract_only_no_model_training",
        data_role="Official training data only; all rows previously exposed to adaptive research",
        feature_schema=dict(numerical=numerical, categorical=["spout_no"], identifier_only=["sample_id"],
                            has_timestamp=False, has_production_batch=False),
        input_sha256={str((DATA / name).relative_to(ROOT).as_posix()): sha(DATA / name)
                      for name in ("train_samples.csv", "train_features.csv")},
        generator_sha256=sha(Path(__file__)),
        sample_id_order_sha256=hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest(),
        old_development_protocol_sha256=old_hashes,
        model_seeds=[260927, 260928], split_seed=SPLIT_SEED, nested_size_seed=SIZE_SEED,
        splitting="Four spout-stratified folds using training spout only; no targets or anonymous-ID chronology",
        folds=folds,
        primary_track="Original 2065-row development folds, exact deployed local reference and matched parent",
        sensitivity_track="Freeze at most two mechanisms after development; refit entire pipelines on these folds",
        sensitivity_feedback="Read once for a frozen batch; later edits based on it are explicitly adaptive, never fresh confirmation",
        size_track="Optional one mechanism; same valid rows, compare nested1377 versus full2065/2066 for both parent and child",
        selection_boundary="No old689 or official receipt reward for proposal ranking; no test data or hidden labels",
        required_refits=["preprocessing", "MDV2 components", "current local baseline", "all teachers", "memory", "pretraining"],
        prohibited_reuse="Old-fold NPZ or model caches cannot be transplanted onto these folds",
        interpretation="Repartitioning known data is sensitivity analysis, not independent validation or an official score prediction",
        numpy_version=np.__version__,
    )
    data = (json.dumps(document, ensure_ascii=False, indent=2) + "\n").encode("utf8")
    if OUTPUT.exists() and OUTPUT.read_bytes() != data:
        raise FileExistsError("Preserve frozen contract; create a versioned successor")
    OUTPUT.write_bytes(data)
    print(json.dumps(dict(output=str(OUTPUT), rows=2754, folds=[(f["train_n"],f["valid_n"]) for f in folds],
                         training_started=False, sha256=sha(OUTPUT)), ensure_ascii=False))


if __name__ == "__main__":
    main()
