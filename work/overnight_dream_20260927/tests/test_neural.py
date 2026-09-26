import importlib.util
from pathlib import Path
import types

import numpy as np
import pytest


SOURCE = Path(__file__).resolve().parents[1] / "neural.py"
spec = importlib.util.spec_from_file_location("night_neural_under_test", SOURCE)
neural = importlib.util.module_from_spec(spec)
spec.loader.exec_module(neural)


def data():
    rng = np.random.default_rng(73)
    x = rng.normal(size=(72, 5))
    y = np.column_stack([300 + 10*x[:, 0] + x[:, 1]**2, 100 + 5*x[:, 2]])
    return x, y, rng.normal(size=(11, 5))


def small(family="direct_attention", **changes):
    return dict(family=family, width=8, depth=1, max_epochs=4,
        min_epochs=2, patience=2, batch_size=32, dropout=.1,
        weight_decay=.01, **changes)


def test_evaluation_rows_do_not_select_epochs_or_transform():
    x, y, xe = data()
    pred, a = neural.fit_predict(small(), x, y, xe, seed=7)
    order = np.arange(len(xe))[::-1]
    pred_b, b = neural.fit_predict(small(), x, y, xe[order], seed=7)
    np.testing.assert_allclose(pred_b, pred[order], rtol=1e-6, atol=1e-5)
    assert a["inner"] == b["inner"]
    assert a["preprocessing_mean"] == b["preprocessing_mean"]
    assert not a["evaluation_labels_used"]
    assert set(a["inner_train_indices"]).isdisjoint(a["inner_stop_indices"])
    np.testing.assert_allclose(a["inner"]["preprocessing_mean"], x[a["inner_train_indices"]].mean(axis=0))
    assert a["actual_epochs"] == a["inner"]["best_epochs"]
    assert np.isfinite(pred).all() and (pred > 0).all()


def test_inner_teacher_cannot_use_inner_stop_labels(monkeypatch):
    x, y, xe = data()
    # Unique row identifier lets us inspect teacher training without changing API.
    x[:, 0] = np.arange(len(x))
    calls = []
    def spy_teacher(tx, ty, ex, feature_names):
        calls.append((set(tx[:, 0].astype(int)), set(ex[:, 0].astype(int))))
        return np.tile(ty.mean(axis=0), (len(ex), 1))
    monkeypatch.setattr(neural, "_teacher_v16", spy_teacher)
    monkeypatch.setattr(neural, "_legacy", lambda: types.SimpleNamespace(_history_components=lambda: (None, None, {})))
    pred, meta = neural.fit_predict(small("residual_attention", teacher_kind="v16", target_scope="time"), x, y, xe, seed=13)
    inner_train, inner_stop = set(meta["inner_train_indices"]), set(meta["inner_stop_indices"])
    assert len(calls) == 8  # inner 3 OOF + full, outer 3 OOF + full.
    for fit_ids, query_ids in calls[:3]:
        assert fit_ids <= inner_train and query_ids <= inner_train
        assert fit_ids.isdisjoint(query_ids)
        assert fit_ids.isdisjoint(inner_stop)
    assert calls[3] == (inner_train, inner_stop)
    np.testing.assert_allclose(pred[:, 0], meta["teacher_eval_predictions"][:, 0], rtol=1e-6)
    assert meta["teacher"]["coverage_exactly_once"]
    assert meta["inner"]["teacher"]["coverage_exactly_once"]


@pytest.mark.parametrize("family", ["direct_attention", "additive_neural"])
def test_missing_features_are_train_imputed_and_log_predictions_finite(family):
    x, y, xe = data()
    x[0, 1], xe[0, 2] = np.nan, np.inf
    p, m = neural.fit_predict(small(family, target="log", pair_count=2 if family == "additive_neural" else 0), x, y, xe)
    assert np.isfinite(p).all() and np.min(p) > 0
    assert m["train_predictions"].shape == y.shape


def test_unknown_or_inactive_recipe_fields_fail():
    with pytest.raises(ValueError, match="Unsupported"):
        neural.validate_recipe({"mix": 1.5})
    with pytest.raises(ValueError, match="pair_count"):
        neural.validate_recipe({"pair_count": 2})
    with pytest.raises(ValueError, match="requires a teacher"):
        neural.validate_recipe({"residual_penalty": .1})


def test_named_pairs_are_explicit_and_unknown_names_fail():
    x, y, xe = data()
    names = ["a", "b", "c", "d", "e"]
    p, m = neural.fit_predict(small("additive_neural", pair_names=[["d", "a"]]), x, y, xe, feature_names=names)
    assert m["actual_pair_indices"] == [[3, 0]]
    assert np.isfinite(p).all()
    with pytest.raises(ValueError, match="Unknown feature"):
        neural.fit_predict(small("additive_neural", pair_names=[["z", "a"]]), x, y, xe, feature_names=names)
