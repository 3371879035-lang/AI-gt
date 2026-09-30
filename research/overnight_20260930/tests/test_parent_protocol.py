import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import parent_protocol as pp


def test_official_training_only_schema():
    x, y, ids, names, protocol = pp.load_dataset()
    assert x.shape == (2754, 22) and y.shape == (2754, 2)
    assert names.tolist() == protocol["feature_names"]
    assert len(set(ids.tolist())) == 2754
    assert all(a.dtype != object for a in (x, y, ids, names))
    assert set(protocol["source_hashes"]) == {"train_samples.csv", "train_features.csv"}


def test_confirmation_separated_from_development_and_gated():
    *_, protocol = pp.load_dataset()
    with pytest.raises(PermissionError):
        pp.get_split(protocol, "confirmation")
    development, confirmation = pp.get_split(protocol, "confirmation", allow_confirmation=True)
    seen = []
    for f in ("dev0", "dev1", "dev2"):
        tr, va = pp.get_split(protocol, f)
        assert set(tr) | set(va) == set(development)
        assert not (set(tr) | set(va)) & set(confirmation)
        seen.extend(va)
    assert sorted(seen) == sorted(development)
    assert protocol["splits"]["confirmation"]["historically_reused"]


def test_reference_nested_oof_label_isolation():
    bundle = pp.get_parent_bundle("dev0", build=True)
    selection_a = set(bundle["selection_train_idx"])
    selection_b = set(bundle["selection_valid_idx"])
    outer_train, outer_valid = set(bundle["train_idx"]), set(bundle["valid_idx"])
    assert not selection_a & selection_b
    assert selection_a | selection_b == outer_train
    for row in bundle["metadata"]["fit_trace"]:
        fit, evaluation = set(row["fit_idx"]), set(row["eval_idx"])
        assert not fit & evaluation
        assert fit <= outer_train and not fit & outer_valid
        if row["stage"].startswith("selection"):
            assert fit <= selection_a and not fit & selection_b
    assert bundle["metadata"]["fit_count"] == 8
    assert bundle["selection_train_oof"].shape == (len(selection_a), 2)


def test_reference_prediction_invariant_to_evaluation_batch():
    x, y, *_ = pp.load_dataset()
    model = pp.fit_reference(x[:120], y[:120])
    alone = model.predict(x[200:201])
    batch = model.predict(np.concatenate((x[200:201], x[500:530])))
    np.testing.assert_allclose(alone, batch[:1], rtol=1e-12, atol=1e-12)


def test_parent_rejects_overlapping_fit_and_evaluation():
    with pytest.raises(ValueError, match="overlap"):
        pp.build_parent(np.array([0, 1, 2, 3, 4, 5]), np.array([5, 6]))


def test_cache_hash_verifies_before_loading(tmp_path):
    pp.get_parent_bundle("dev0", build=True)
    import shutil
    for name in ("protocol.json", "dataset.npz"):
        shutil.copyfile(pp.DATA / name, tmp_path / name)
    (tmp_path / "dataset.npz").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="hash mismatch"):
        pp.load_dataset(tmp_path)


def test_v16_reference_nested_teacher_isolation_and_common_recipe():
    hashes = []
    for fold in ("dev0", "dev1", "dev2"):
        bundle = pp.get_parent_bundle(fold, kind="v16_reference", build=True)
        hashes.append(bundle["metadata"]["parent_recipe_hash"])
        a, b = set(bundle["selection_train_idx"]), set(bundle["selection_valid_idx"])
        outer_valid = set(bundle["valid_idx"])
        for fit in bundle["metadata"]["fit_trace"]:
            assert not set(fit["fit_idx"]) & outer_valid
            if fit["stage"].startswith("selection"):
                assert set(fit["fit_idx"]) <= a
                assert not set(fit["fit_idx"]) & b
        assert bundle["metadata"]["kind"] == "v16_reference"
        assert bundle["metadata"]["official_score"] is None
    assert len(set(hashes)) == 1


def test_v16_components_apply_no_evaluation_batch_adaptation():
    x, y, *_ = pp.load_dataset()
    model = pp.fit_v16_reference(x[:180], y[:180])
    alone = model.predict(x[200:201])
    batch = model.predict(np.concatenate((x[200:201], x[500:510])))
    np.testing.assert_allclose(alone, batch[:1], rtol=1e-12, atol=1e-12)
