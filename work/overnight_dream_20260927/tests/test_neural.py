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


@pytest.mark.parametrize("pairs", [None, [["a", "b"]]])
def test_inner_teacher_cannot_use_inner_stop_labels(monkeypatch, pairs):
    x, y, xe = data()
    # Unique row identifier lets us inspect teacher training without changing API.
    x[:, 0] = np.arange(len(x))
    calls = []
    def spy_teacher(tx, ty, ex, feature_names):
        calls.append((set(tx[:, 0].astype(int)), set(ex[:, 0].astype(int))))
        return np.tile(ty.mean(axis=0), (len(ex), 1))
    monkeypatch.setattr(neural, "_teacher_v16", spy_teacher)
    monkeypatch.setattr(neural, "_legacy", lambda: types.SimpleNamespace(_history_components=lambda: (None, None, {})))
    pred, meta = neural.fit_predict(small("residual_attention", teacher_kind="v16", target_scope="time", pair_names=pairs), x, y, xe, seed=13, feature_names=["a", "b", "c", "d", "e"])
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
    if pairs:
        assert meta["pair_tokens"]["token_start_column"] == 7
        assert meta["network_input_dimensions"] == 8
        assert meta["actual_pair_indices"] == [[0, 1]]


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


def test_attention_product_tokens_are_train_only_and_affect_predictions():
    import torch
    a = np.array([[1, 2, 9], [2, 3, 8], [-1, 1, 7]], dtype=np.float32)
    ae = np.array([[1, 3, 6], [2, 2, 5]], dtype=np.float32)
    augmented, evaluation, meta = neural._attention_pair_tokens(a, ae, [(0, 1)])
    _, changed, changed_meta = neural._attention_pair_tokens(a, ae * 100, [(0, 1)])
    assert changed_meta == meta
    np.testing.assert_array_equal(augmented[:, :3], a)
    np.testing.assert_array_equal(evaluation[:, :3], ae)
    np.testing.assert_allclose(evaluation[:, 3], (ae[:, 0]*ae[:, 1] - np.mean(a[:, 0]*a[:, 1])) / np.std(a[:, 0]*a[:, 1]))
    p = neural.validate_recipe(small(pair_names=[["a", "b"]]))
    p["_pair_indices"] = [(0, 1)]
    net = neural._build_net(4, p).eval()
    with torch.no_grad():
        net.skip.weight[0, 3] = 1
        prediction = net(torch.tensor(evaluation)).numpy()
    np.testing.assert_allclose(prediction[:, 0], evaluation[:, 3])
    assert prediction[0, 0] != prediction[1, 0]


def test_bivariate_subnet_distinguishes_equal_products():
    import torch
    # Main-effect heads are zero: any difference must come from the pair subnet.
    points = torch.tensor([[.5, 2.], [1., 1.]])
    outputs = {}
    for mode in ("product", "bivariate"):
        p = neural.validate_recipe(small("additive_neural", pair_names=[["a", "b"]], pair_mode=mode))
        p["_pair_indices"] = [(0, 1)]
        net = neural._build_net(2, p).eval()
        with torch.no_grad():
            net.input_weight.zero_()
            net.input_weight[2, 0] = 1
            net.head_weight[2, 0, 0] = 1
            if net.pair_second_weight is not None:
                net.pair_second_weight.zero_()
                net.pair_second_weight[0, 0] = .2
            outputs[mode] = net(points).numpy()[:, 0]
    np.testing.assert_allclose(outputs["product"][0], outputs["product"][1])
    assert abs(outputs["bivariate"][0] - outputs["bivariate"][1]) > .01


@pytest.mark.parametrize("recipe", [
    {"pair_mode": "unknown"},
    {"pair_mode": "bivariate", "pair_names": [["a", "b"]]},
    {"family": "additive_neural", "pair_mode": "bivariate"},
    {"family": "additive_neural", "pair_mode": "bivariate", "pair_names": []},
    {"family": "additive_neural", "pair_names": [["a", "b"]], "pair_count": 1},
])
def test_invalid_pair_modes_are_rejected(recipe):
    with pytest.raises(ValueError):
        neural.validate_recipe(recipe)


def test_bivariate_fit_keeps_evaluation_out_of_early_stopping():
    x, y, xe = data()
    recipe = small("additive_neural", pair_names=[["a", "b"]], pair_mode="bivariate")
    names = ["a", "b", "c", "d", "e"]
    pred, meta = neural.fit_predict(recipe, x, y, xe, seed=47, feature_names=names)
    other, other_meta = neural.fit_predict(recipe, x, y, xe[::-1], seed=47, feature_names=names)
    np.testing.assert_allclose(pred[::-1], other, rtol=1e-6)
    assert meta["inner"] == other_meta["inner"]
    assert "Two-coordinate" in meta["pair_definition"]


@pytest.mark.parametrize("target", ["raw", "log"])
def test_subset_preserves_full_teacher_and_oof_gain_is_training_only(monkeypatch, target):
    x, y, xe = data()
    names = ["a", "b", "c", "d", "e"]
    calls = []
    def teacher(tx, ty, ex, feature_names):
        assert tx.shape[1] == ex.shape[1] == 5
        assert feature_names == names
        calls.append((tx.copy(), ty.copy(), ex.copy()))
        return np.tile(ty.mean(axis=0), (len(ex), 1))
    monkeypatch.setattr(neural, "_teacher_v16", teacher)
    monkeypatch.setattr(neural, "_legacy", lambda: types.SimpleNamespace(_history_components=lambda: (None, None, {})))
    recipe = small("residual_attention", teacher_kind="v16", input_features=["d", "b"],
        pair_names=[["b", "d"]], residual_scale="oof_residual", target=target)
    pred, meta = neural.fit_predict(recipe, x, y, xe, seed=71, feature_names=names)
    assert len(calls) == 8
    np.testing.assert_array_equal(calls[-1][0], x)
    assert meta["network_feature_indices"] == [3, 1]
    assert meta["actual_pair_indices"] == [[1, 0]]
    assert meta["teacher_input_dimensions"] == 5
    assert meta["network_input_dimensions"] == 5  # 2 selected + 2 teacher + 1 product.
    np.testing.assert_allclose(meta["preprocessing_mean"], x[:, [3, 1]].mean(axis=0))
    for stage, stage_y in [(meta, y), (meta["inner"], y[meta["inner_train_indices"]])]:
        oof = np.empty_like(stage_y)
        original = np.arange(len(y)) if stage is meta else np.array(meta["inner_train_indices"])
        for fold in stage["teacher"]["oof_trace"]:
            mask = np.isin(original, fold["prediction_indices"])
            oof[mask] = y[fold["train_indices"]].mean(axis=0)
        actual = np.log(stage_y) if target == "log" else stage_y
        teacher_coords = np.log(oof) if target == "log" else oof
        expected = np.maximum(((actual - teacher_coords) / np.std(actual, axis=0)).std(axis=0), 1e-6)
        np.testing.assert_allclose(stage["correction_gain"], expected)
    _, changed = neural.fit_predict(recipe, x, y, xe * 100, seed=71, feature_names=names)
    assert changed["inner"] == meta["inner"]
    assert changed["correction_gain"] == meta["correction_gain"]
    np.testing.assert_array_equal(changed["train_predictions"], meta["train_predictions"])


def test_default_representation_equals_explicit_identity():
    x, y, xe = data()
    names = ["a", "b", "c", "d", "e"]
    a, ma = neural.fit_predict(small(), x, y, xe, seed=51, feature_names=names)
    b, mb = neural.fit_predict(small(input_features=names, residual_scale="target"), x, y, xe, seed=51, feature_names=names)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(ma["train_predictions"], mb["train_predictions"])
    assert ma["inner"] == mb["inner"]
    assert ma["correction_gain"] == [1., 1.]


@pytest.mark.parametrize("recipe", [
    {"input_features": []}, {"input_features": ["a", "a"]},
    {"input_features": "a"}, {"input_features": [7]},
    {"residual_scale": "invalid"}, {"residual_scale": "oof_residual"},
])
def test_invalid_input_or_residual_representation(recipe):
    with pytest.raises(ValueError):
        neural.validate_recipe(recipe)


def test_pairs_must_belong_to_selected_features():
    x, y, xe = data()
    with pytest.raises(ValueError, match="excluded"):
        neural.fit_predict(small(input_features=["a", "b"], pair_names=[["a", "c"]]),
            x, y, xe, feature_names=["a", "b", "c", "d", "e"])
    with pytest.raises(ValueError, match="unique feature_names"):
        neural.fit_predict(small(input_features=["a"]), x, y, xe)


@pytest.mark.parametrize("target", ["raw", "log"])
def test_nonunit_residual_gain_is_applied_to_inference(monkeypatch, target):
    import torch
    x, y, xe = data()
    class ConstantCorrection(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.output = torch.nn.Parameter(torch.tensor([.3, .4]))
        def forward(self, features):
            return self.output.expand(len(features), 2)
    teacher_train = y * np.array([.95, 1.05])
    teacher_eval = np.tile(y.mean(axis=0), (len(xe), 1))
    monkeypatch.setattr(neural, "_teachers", lambda *args: (teacher_train, teacher_eval, {}))
    monkeypatch.setattr(neural, "_build_net", lambda *args: ConstantCorrection())
    recipe = neural.validate_recipe(small("residual_attention", teacher_kind="v16", target=target, residual_scale="oof_residual"))
    recipe.update(_input_indices=list(range(5)), _network_names=None, _pair_indices=[])
    pred, meta = neural._stage(x, y, xe, recipe, 91, None, np.arange(len(x)), fixed_epochs=0)
    delta = np.array([.3, .4]) * meta["correction_gain"] * np.array(meta["target_scale"])
    expected = np.exp(np.log(teacher_eval) + delta) if target == "log" else teacher_eval + delta
    np.testing.assert_allclose(pred, expected, rtol=1e-6, atol=1e-5)


def test_joint_attention_gets_gradients_from_zero_head_and_original_inputs():
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(123)
    p = neural.validate_recipe(small("additive_neural", additive_attention=True,
        attention_width=8, attention_scale=.1, pair_names=[["a", "b"]], pair_mode="bivariate"))
    p["_pair_indices"] = [(0, 1)]
    net = neural._build_net(5, p).eval()
    x = torch.randn(16, 5)
    target = torch.stack([x[:, 0] * x[:, 1], x[:, 2] + 1], dim=1)
    assert net.main.channels == 6
    assert net.attention.feature_weight.shape == (5, 8)
    torch.testing.assert_close(net(x), torch.zeros((16, 2)))
    opt = torch.optim.AdamW(net.parameters(), lr=.01, weight_decay=0)
    for step in range(2):
        opt.zero_grad()
        (net(x) - target).square().mean().backward()
        assert net.main.head_weight.grad.abs().sum() > 0
        assert net.attention.head.weight.grad.abs().sum() > 0
        if step == 1:
            assert net.attention.feature_weight.grad.abs().sum() > 0
        opt.step()
    assert net.attention(x).abs().sum() > 0
    torch.testing.assert_close(net(x), net.main(x) + .1 * net.attention(x))


@pytest.mark.parametrize("recipe", [
    {"additive_attention": 1}, {"additive_attention": True},
    {"attention_scale": .5}, {"attention_width": 8}, {"attention_depth": 2},
    {"family": "additive_neural", "additive_attention": True, "attention_scale": 0},
    {"family": "additive_neural", "additive_attention": True, "attention_width": 7},
    {"family": "additive_neural", "additive_attention": True, "attention_depth": 0},
    {"teacher_eval_mode": "unknown"}, {"teacher_eval_mode": "crossfit_mean"},
])
def test_invalid_joint_attention_and_teacher_settings_fail(recipe):
    with pytest.raises(ValueError):
        neural.validate_recipe(recipe)


def test_full_teacher_default_and_disabled_joint_branch_preserve_predictions():
    x, y, xe = data()
    old, old_meta = neural.fit_predict(small("additive_neural", pair_count=2), x, y, xe, seed=35)
    explicit, meta = neural.fit_predict(small("additive_neural", pair_count=2,
        additive_attention=False, attention_scale=.1, attention_width=32, attention_depth=1,
        teacher_eval_mode="full"), x, y, xe, seed=35)
    np.testing.assert_array_equal(old, explicit)
    np.testing.assert_array_equal(old_meta["train_predictions"], meta["train_predictions"])
    assert old_meta["inner"] == meta["inner"]


def test_crossfit_mean_uses_only_fold_fits_and_same_oof_training(monkeypatch):
    x, y, xe = data()
    x[:, 0] = np.arange(len(x))
    xe[:, 0] = 1000 + np.arange(len(xe))
    calls = []
    def teacher(tx, ty, ex, feature_names):
        calls.append((set(tx[:, 0].astype(int)), ex[:, 0].astype(int).tolist()))
        # Row-count dependence distinguishes averaging fold fits from a full fit.
        return np.tile(ty.mean(axis=0) + len(tx) * .1, (len(ex), 1))
    monkeypatch.setattr(neural, "_teacher_v16", teacher)
    monkeypatch.setattr(neural, "_legacy", lambda: types.SimpleNamespace(_history_components=lambda: (None, None, {})))
    recipe = neural.validate_recipe(small("residual_attention", teacher_kind="v16", teacher_eval_mode="crossfit_mean"))
    oof, pred, meta = neural._teachers(x, y, xe, recipe, 41, None, np.arange(len(x)))
    assert len(calls) == 3 == meta["fit_count"]
    assert meta["component_fit_count"] == 6
    means = []
    for (fit_ids, query_ids), trace in zip(calls, meta["oof_trace"]):
        assert len(fit_ids) == 48
        assert query_ids[-len(xe):] == xe[:, 0].astype(int).tolist()
        assert fit_ids.isdisjoint(query_ids)
        assert sorted(fit_ids) == sorted(trace["train_indices"])
        means.append(y[list(fit_ids)].mean(axis=0) + len(fit_ids) * .1)
    np.testing.assert_allclose(pred, np.tile(np.mean(means, axis=0), (len(xe), 1)))
    assert meta["evaluation_teacher_train_indices"] is None
    assert len(meta["evaluation_teacher_fold_train_indices"]) == 3
    calls.clear()
    full_oof, full_pred, full_meta = neural._teachers(x, y, xe, dict(recipe, teacher_eval_mode="full"), 41, None, np.arange(len(x)))
    assert len(calls) == 4 == full_meta["fit_count"]
    np.testing.assert_array_equal(oof, full_oof)
    assert not np.allclose(pred, full_pred)


def test_hybrid_crossfit_nested_stopping_and_outer_independence(monkeypatch):
    x, y, xe = data()
    x[:, 0] = np.arange(len(x))
    xe[:, 0] = 1000 + np.arange(len(xe))
    calls = []
    def teacher(tx, ty, ex, feature_names):
        calls.append((set(tx[:, 0].astype(int)), set(ex[:, 0].astype(int))))
        return np.tile(ty.mean(axis=0), (len(ex), 1))
    monkeypatch.setattr(neural, "_teacher_v16", teacher)
    monkeypatch.setattr(neural, "_legacy", lambda: types.SimpleNamespace(_history_components=lambda: (None, None, {})))
    recipe = small("additive_neural", teacher_kind="v16", teacher_eval_mode="crossfit_mean",
        additive_attention=True, attention_width=8, attention_scale=.5, target="log",
        pair_names=[["b", "c"]], pair_mode="bivariate")
    names = ["a", "b", "c", "d", "e"]
    pred, meta = neural.fit_predict(recipe, x, y, xe, seed=14, feature_names=names)
    assert len(calls) == 6
    assert meta["fit_count"] == 14  # Two networks + 6 fits of two teacher components.
    inner_train, inner_stop = set(meta["inner_train_indices"]), set(meta["inner_stop_indices"])
    for train_ids, query_ids in calls[:3]:
        assert train_ids < inner_train
        assert train_ids.isdisjoint(inner_stop)
        assert inner_stop <= query_ids
        assert train_ids.isdisjoint(query_ids)
    assert meta["main_parameters"] + meta["attention_parameters"] == meta["trainable_parameters"]
    assert meta["attention_input_dimensions"] == 7  # Five originals plus two teacher columns.
    assert meta["pair_tokens"]["count"] == 0
    reverse, reverse_meta = neural.fit_predict(recipe, x, y, xe[::-1], seed=14, feature_names=names)
    np.testing.assert_allclose(reverse, pred[::-1], rtol=1e-6)
    assert meta["inner"] == reverse_meta["inner"]
    _, changed = neural.fit_predict(recipe, x, y, xe * 100, seed=14, feature_names=names)
    assert meta["inner"] == changed["inner"]
    np.testing.assert_array_equal(meta["train_predictions"], changed["train_predictions"])
