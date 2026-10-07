import importlib.util
from pathlib import Path

import numpy as np
import pytest


SPEC = importlib.util.spec_from_file_location("structural_distribution", Path(__file__).resolve().parents[1] / "distribution.py")
distribution = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(distribution)


def data():
    rng = np.random.default_rng(17)
    x = rng.normal(size=(80, 4))
    y = np.exp(np.c_[6 + .10 * x[:, 0], 4.8 + .08 * x[:, 1]] + rng.normal(0, .015, (80, 2)))
    return x, y, rng.normal(size=(11, 4))


def recipe(mode="median_mae", scope="both"):
    return {"mode": mode, "target_scope": scope, "width": 8, "depth": 1,
            "epochs": 8, "min_epochs": 4, "patience": 4, "eval_every": 1, "batch_size": 32}


def test_unknown_fields_and_quantile_grid_rejected():
    with pytest.raises(ValueError, match="Unknown recipe"):
        distribution.validate_recipe({"outer_stop_labels": [1]})
    with pytest.raises(ValueError, match="fixes quantiles"):
        distribution.validate_recipe({"quantiles": [.2, .5, .8]})
    with pytest.raises(ValueError):
        distribution.validate_recipe({"epochs": True})


def test_quantiles_are_positive_noncrossing_and_deployment_uses_median():
    x, y, xe = data()
    p, m = distribution.fit_predict(recipe("auxiliary_quantiles"), x, y, xe, seed=71)
    q = m["eval_quantiles"]
    tq = m["train_quantiles"]
    assert q.shape == (len(xe), 2, 3)
    assert np.isfinite(q).all() and (q > 0).all()
    assert (np.diff(q, axis=-1) >= 0).all() and (np.diff(tq, axis=-1) >= 0).all()
    np.testing.assert_array_equal(p, q[:, :, 1])
    np.testing.assert_array_equal(m["train_predictions"], tq[:, :, 1])
    assert m["actual_epochs"] == m["inner"]["selected_epochs"]
    assert m["inner"]["actual_epochs"] >= 4
    assert m["fit_count"] == 2


@pytest.mark.parametrize("mode", ["median_mae", "auxiliary_quantiles"])
def test_eval_features_cannot_change_fit_or_inner_stopping(mode):
    x, y, xe = data()
    _, a = distribution.fit_predict(recipe(mode), x, y, xe, seed=8)
    _, b = distribution.fit_predict(recipe(mode), x, y, np.vstack([xe * 50, xe[:3]]), seed=8)
    assert a["inner"] == b["inner"]
    assert a["fitted_state_sha256"] == b["fitted_state_sha256"]
    assert a["preprocessing_mean"] == b["preprocessing_mean"]
    assert a["actual_epochs"] == b["actual_epochs"]
    np.testing.assert_array_equal(a["train_predictions"], b["train_predictions"])


def test_scaling_fit_rows_and_refit_are_exact():
    x, y, xe = data()
    _, m = distribution.fit_predict(recipe(), x, y, xe, seed=41)
    tr, va = np.array(m["inner_train_indices"]), np.array(m["inner_stop_indices"])
    assert not set(tr) & set(va) and sorted(np.r_[tr, va]) == list(range(len(x)))
    np.testing.assert_allclose(m["inner"]["preprocessing_mean"], x[tr].mean(0))
    np.testing.assert_allclose(m["inner"]["loss_scale"], y[tr].mean(0))
    np.testing.assert_allclose(m["preprocessing_mean"], x.mean(0))
    np.testing.assert_allclose(m["loss_scale"], y.mean(0))
    assert m["inner"]["training_data_sha256"] != m["training_data_sha256"]


def test_backbone_and_median_initialization_match_but_extra_parameters_are_reported():
    import torch
    x, y, _ = data()
    p0 = distribution.validate_recipe(recipe())
    p1 = distribution.validate_recipe(recipe("auxiliary_quantiles"))
    a = distribution._model(4, y, [0, 1], p0, 42)
    b = distribution._model(4, y, [0, 1], p1, 42)
    for part in ("backbone", "median_head"):
        for w0, w1 in zip(getattr(a, part).parameters(), getattr(b, part).parameters()):
            assert torch.equal(w0, w1)
    with torch.no_grad():
        np.testing.assert_array_equal(a(torch.tensor(x, dtype=torch.float32)).numpy(),
                                      b(torch.tensor(x, dtype=torch.float32)).numpy()[:, :, 1])
    expected_extra = 2 * (p1["width"] + 1) * 2
    assert sum(w.numel() for w in b.parameters()) - sum(w.numel() for w in a.parameters()) == expected_extra


def test_inactive_column_is_marked_for_runner_replacement():
    x, y, xe = data()
    p, m = distribution.fit_predict(recipe("auxiliary_quantiles", "time"), x, y, xe, seed=1)
    np.testing.assert_array_equal(p[:, 0], np.full(len(xe), np.median(y[:, 0])))
    assert m["active_target_indices"] == [1]
    assert np.isnan(m["eval_quantiles"][:, 0]).all()
    assert m["auxiliary_head_parameters"] > 0
    assert "must preserve champion" in m["inactive_target_policy"]


def test_invalid_data_rejected():
    x, y, xe = data()
    xe[0, 0] = np.nan
    with pytest.raises(ValueError, match="Finite"):
        distribution.fit_predict(recipe(), x, y, xe)
