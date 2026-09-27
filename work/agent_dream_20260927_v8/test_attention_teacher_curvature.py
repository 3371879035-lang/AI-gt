"""Synthetic boundary tests for the fitting-only teacher curvature target."""
from pathlib import Path
import importlib.util

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent
NAMES = ['a', 'b', 'c', 'spout_no']


def load(path, name):
    assert path.exists(), 'Fitting-only teacher curvature implementation is missing'
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def current():
    return load(HERE / 'attention_teacher_curvature.py', 'v8_teacher_curve_test')


def recipe(weight=1):
    return dict(epochs=4, min_epochs=4, patience=10, eval_every=1, width=4, depth=1,
                batch_size=16, backbone='additive', input_features=NAMES,
                pair_names=[['a', 'b'], ['b', 'c'], ['c', 'spout_no']],
                interaction_kind='product_augmented', relation_mode='vector_attention',
                relation_pair_count=3, consistency_weight=weight, target_scope='time')


def data():
    rng = np.random.default_rng(120)
    x = rng.normal(size=(40, 4)); x[:, 3] = np.arange(40) % 2
    y = np.column_stack([60. + x[:, 0], 80. + 7. * x[:, 0] + 2. * x[:, 1] ** 2])
    return x, y, x[:5] + [.1, .2, .3, 0.]


def test_penalty_targets_teacher_curvature_and_detaches_endpoints_teacher():
    m = current()
    middle = torch.tensor([[7.], [6.]], requires_grad=True)
    left = torch.tensor([[2.], [4.]], requires_grad=True)
    right = torch.tensor([[6.], [4.]], requires_grad=True)
    teacher = torch.tensor([[2.], [-2.]], requires_grad=True)
    penalty = m.curvature_penalty(middle, left, right, teacher, torch.tensor([2.]))
    assert penalty.item() == 1.25  # mean(|3-2|/2, |2-(-2)|/2)
    penalty.backward()
    assert middle.grad.abs().sum() > 0
    assert left.grad is None and right.grad is None and teacher.grad is None
    assert m.curvature_penalty(middle.detach(), left, right,
                               torch.tensor([[3.], [2.]]), torch.tensor([2.])).item() == 0.


@pytest.mark.parametrize('explicit', [False, True])
def test_zero_weight_exactly_matches_r24_predictions_curves_and_state(explicit):
    m = current()
    old = load(HERE.parent / 'structural_dream_20260927_r24_relation_control/relations.py', 'r24_teacher_curve_parent')
    x, y, q = data(); p = recipe(0); base = {k: v for k, v in p.items() if k != 'consistency_weight'}
    if not explicit: p.pop('consistency_weight')
    a, ma = m.fit_predict(p, x, y, q, 91, NAMES)
    b, mb = old.fit_predict(base, x, y, q, 91, NAMES)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(ma['train_predictions'], mb['train_predictions'])
    assert ma['actual_fit_count'] == 2 and ma['teacher_fit_count'] == 0
    for key in ('fitted_state_sha256', 'curve', 'selected_epochs', 'preprocessing_mean', 'preprocessing_scale'):
        assert ma[key] == mb[key]
        assert ma['inner'][key] == mb['inner'][key]


def test_teacher_matches_fixed_epoch_scalar_parent_even_short_student_refit():
    m = current(); x, y, q = data(); p = m.validate_recipe(recipe())
    _, student = m._stage(x, y, [1], p, 91, epochs=1)
    scalar = {**p, 'relation_mode': 'scalar', 'relation_pair_count': 0, 'consistency_weight': 0.}
    old = load(HERE.parent / 'structural_dream_20260927_r24_relation_control/relations.py', 'r24_scalar_teacher_parent')
    old_scalar = {k: v for k, v in scalar.items() if k != 'consistency_weight'}
    expected_infer, expected = old._stage(x, y, [1], old_scalar, 91, epochs=4)
    assert student['actual_epochs'] == 1
    assert student['teacher']['actual_epochs'] == student['teacher_fixed_epochs'] == 4
    assert student['teacher']['fitted_state_sha256'] == expected['fitted_state_sha256']
    assert student['teacher']['training_data_sha256'] == m._hash_arrays(x, y)
    assert student['teacher_recipe'] == scalar
    assert student['teacher']['consistency_active'] is False
    neighbors = np.asarray(student['neighbor_indices']);ids = np.flatnonzero(neighbors >= 0)
    target = expected_infer((x[ids] + x[neighbors[ids]]) * .5) - .5 * (
        expected_infer(x)[ids] + expected_infer(x)[neighbors[ids]])
    assert student['teacher_curvature_sha256'] == m._hash_arrays(target)


def test_exactly_four_stage_fits_teacher_never_receives_stop_inputs(monkeypatch):
    m = current(); x, y, q = data(); observed = []; original = m._stage
    def observed_stage(a, b, cols, p, seed, **kw):
        observed.append((a.copy(), b.copy(), dict(p), dict(kw)))
        return original(a, b, cols, p, seed, **kw)
    monkeypatch.setattr(m, '_stage', observed_stage)
    _, meta = m.fit_predict(recipe(), x, y, q, 91, NAMES)
    assert len(observed) == meta['actual_fit_count'] == 4
    assert meta['fit_count'] == 4
    assert meta['teacher_fit_count'] == 2 and meta['student_fit_count'] == 2
    teachers = [(a, b, p, k) for a, b, p, k in observed if k.get('teacher_prior') is False]
    assert len(teachers) == 2
    train_ids = np.asarray(meta['inner_train_indices'])
    for (a, b, p, kw), ids in zip(teachers, [train_ids, np.arange(len(x))]):
        np.testing.assert_array_equal(a, x[ids]); np.testing.assert_array_equal(b, y[ids])
        assert kw.get('stop_x') is None and kw.get('stop_y') is None
        assert kw['epochs'] == 4 and p['relation_mode'] == 'scalar' and p['relation_pair_count'] == 0
        assert p['consistency_weight'] == 0
    assert meta['synthetic_midpoints_are_labeled_data'] is False
    assert any(r['train_teacher_curvature_penalty'] > 0 for r in meta['inner']['curve'])
    assert meta['teacher_runtime_seconds'] > 0


def test_stop_inputs_cannot_change_teacher_identity_neighbors_or_transform():
    m = current(); x, y, q = data(); p = m.validate_recipe(recipe())
    fa, a = m._stage(x[:30], y[:30], [1], p, 91, stop_x=x[30:], stop_y=y[30:])
    changed = x[30:].copy(); changed[:, :3] += 1e5; changed[:, 3] = 999
    fb, b = m._stage(x[:30], y[:30], [1], p, 91, stop_x=changed, stop_y=y[30:] + 100)
    for key in ('neighbor_indices', 'neighbor_fit_sha256', 'preprocessing_mean', 'preprocessing_scale',
                'fitted_state_sha256', 'teacher_curvature_sha256'):
        assert a[key] == b[key]
    for key in ('training_data_sha256', 'fitted_state_sha256', 'actual_epochs'):
        assert a['teacher'][key] == b['teacher'][key]
    np.testing.assert_array_equal(fa(q), fb(q))


def test_query_batch_does_not_change_teacher_or_candidate_and_preserves_positive_shape():
    m = current(); x, y, q = data(); p = recipe()
    a, ma = m.fit_predict(p, x, y, q, 91, NAMES)
    b, mb = m.fit_predict(p, x, y, np.vstack([q, np.full((3, 4), 1e4)]), 91, NAMES)
    np.testing.assert_array_equal(a, b[:len(q)])
    np.testing.assert_array_equal(ma['train_predictions'], mb['train_predictions'])
    assert ma['fitted_state_sha256'] == mb['fitted_state_sha256']
    assert ma['teacher']['fitted_state_sha256'] == mb['teacher']['fitted_state_sha256']
    assert a.shape == (5, 2) and np.isfinite(b).all() and (b > 0).all()
    with pytest.raises(TypeError): m.fit_predict(p, x, y, q, y_eval=y[:len(q)])


@pytest.mark.parametrize('change', [{'mode': 'auxiliary_quantiles'}, {'target_scope': 'both'},
                                     {'target_scope': 'iron'}, {'consistency_weight': .5}])
def test_enabled_teacher_prior_rejects_unsupported_recipe(change):
    with pytest.raises(ValueError): current().validate_recipe({**recipe(), **change})


def test_disabled_teacher_recursion_cannot_silently_keep_enabled_prior():
    m = current(); x, y, _ = data()
    with pytest.raises(ValueError, match='teacher|prior'):
        m._stage(x, y, [1], m.validate_recipe(recipe()), 91, teacher_prior=False)
