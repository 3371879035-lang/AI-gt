"""Small actual fits test isolation, numerical validity, and genuine learning."""
import importlib.util
import sys
from pathlib import Path
import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import learners


@pytest.fixture
def data():
    rng = np.random.default_rng(41)
    x = rng.normal(size=(72, 5))
    y = np.column_stack([100 + 12*x[:, 0] + 3*x[:, 1]**2, 30 + 4*x[:, 0] - 2*x[:, 2]])
    return x[:60], y[:60], x[60:]


@pytest.mark.parametrize('kind', learners.TARGETS)
def test_target_coordinate_roundtrip(data, kind):
    _, y, _ = data
    tf = learners.TargetTransform(kind).fit(y)
    np.testing.assert_allclose(tf.decode(tf.encode(y)), y, rtol=1e-6)


@pytest.mark.parametrize('family', learners.FAMILIES)
def test_real_fit_shape_finite_and_deterministic(data, family):
    x, y, xe = data
    recipe = dict(family=family, epochs=2, depth=0, width=64, target='latent')
    p, meta = learners.fit_predict(recipe, x, y, xe, seed=7)
    again, _ = learners.fit_predict(recipe, x, y, xe, seed=7)
    assert p.shape == (12, 2)
    assert np.isfinite(p).all() and (p > 0).all()
    np.testing.assert_allclose(p, again, rtol=0, atol=1e-8)
    assert meta['fit_count'] >= 1 and meta['runtime_seconds'] > 0
    if family in ('resmlp', 'feature_attention', 'residual_mlp'):
        assert meta['actual_epochs'] == 2 and meta['trainable_parameters'] > 1000
    else:
        assert 'epochs' in meta['inactive_parameters']


@pytest.mark.parametrize('representation', learners.REPRESENTATIONS)
def test_eval_values_do_not_fit_scaling_or_affect_other_rows(data, representation):
    x, y, xe = data
    recipe = dict(family='rff_ridge', representation=representation)
    original, m1 = learners.fit_predict(recipe, x, y, xe)
    altered = xe.copy()
    altered[1:] *= 1e6
    changed, m2 = learners.fit_predict(recipe, x, y, altered)
    assert m1['preprocessing_mean'] == m2['preprocessing_mean']
    assert m1['preprocessing_scale'] == m2['preprocessing_scale']
    np.testing.assert_allclose(original[0], changed[0], rtol=0, atol=1e-8)


def test_teacher_is_inner_oof_and_cost_is_counted(data, monkeypatch):
    x, y, xe = data
    calls = []
    real_teacher = learners._teacher
    def checked_teacher(tx, ty, ex, *args):
        calls.append((tx.copy(), ex.copy()))
        return real_teacher(tx, ty, ex, *args)
    monkeypatch.setattr(learners, '_teacher', checked_teacher)
    _, meta = learners.fit_predict(dict(family='residual_mlp', epochs=2), x, y, xe)
    assert len(calls) == 4 and meta['teacher_fit_count'] == 4 and meta['fit_count'] == 5
    assert meta['teacher_oof']
    for tx, ex in calls[:3]:
        assert len(tx) == 40 and len(ex) == 20
        assert not set(map(tuple, tx)) & set(map(tuple, ex))
    np.testing.assert_array_equal(calls[3][0], x)
    np.testing.assert_array_equal(calls[3][1], xe)


def test_neural_reduces_error_on_learnable_signal(data):
    x, y, xe = data
    truth = np.column_stack([100 + 12*xe[:, 0] + 3*xe[:, 1]**2, 30 + 4*xe[:, 0] - 2*xe[:, 2]])
    p, _ = learners.fit_predict(dict(family='resmlp', target='raw', epochs=120), x, y, xe)
    assert np.mean(np.abs(p - truth) / truth.mean(axis=0)) < .5 * np.mean(np.abs(y.mean(axis=0) - truth) / truth.mean(axis=0))


@pytest.mark.parametrize('bad_value', [0, -1, np.nan, np.inf])
def test_rejects_invalid_target(data, bad_value):
    x, y, xe = data
    y[0, 0] = bad_value
    with pytest.raises(ValueError, match='Targets'):
        learners.fit_predict({}, x, y, xe)


def test_imputation_train_only_and_all_missing_column(data):
    x, y, xe = data
    x[:, 3] = np.nan
    x[0, 0] = np.inf
    p, _ = learners.fit_predict(dict(family='spline_interactions'), x, y, xe)
    assert np.isfinite(p).all()


def test_rejects_unrecognized_family(data):
    with pytest.raises(ValueError, match='Unknown'):
        learners.fit_predict(dict(family='pretend_tabm'), *data)


@pytest.mark.parametrize('family', ['rff_ridge', 'local_ridge', 'spline_interactions'])
def test_linear_log_coordinate_variants_are_not_fake_novelty(data, family):
    expected, _ = learners.fit_predict(dict(family=family, target='log'), *data)
    for target in ('latent', 'rate'):
        p, meta = learners.fit_predict(dict(family=family, target=target), *data)
        np.testing.assert_array_equal(expected, p)
        assert meta['effective_target'] == 'log'


def test_historical_teacher_uses_frozen_source_and_inner_oof(monkeypatch):
    import hashlib
    _, names, hashes = learners._history_components()
    source = HERE.parent / 'v20y_final_20260926' / 'v16_pipeline.py'
    assert hashes['v16_pipeline.py'] == hashlib.sha256(source.read_bytes()).hexdigest()
    from core import read_train
    df = read_train(HERE.parent / 'v20y_final_20260926' / 'data').iloc[:90]
    x = df[names].to_numpy(float)
    y = df[['tap_iron', 'tap_time_len']].to_numpy(float)
    calls = []
    original = learners._teacher_v16
    def record(tx, ty, ex, feature_names):
        calls.append((tx.copy(), ex.copy()))
        return original(tx, ty, ex, feature_names)
    monkeypatch.setattr(learners, '_teacher_v16', record)
    pred, meta = learners.fit_predict(dict(family='residual_mlp', teacher_kind='v16_components', epochs=2), x[:72], y[:72], x[72:], feature_names=names)
    assert np.isfinite(pred).all()
    assert len(calls) == 4 and meta['teacher_component_fit_count'] == 8 and meta['fit_count'] == 9
    assert meta['teacher_family'] == 'V16_joint_IMQ_and_pressure_Time_components_retrained'
    assert meta['teacher_source_sha256'] == hashes
    assert meta['teacher_oof_coverage_exactly_once']
    for tx, ex in calls[:3]:
        assert not set(map(tuple, tx)) & set(map(tuple, ex))
    assert all(t['overlap'] == 0 for t in meta['teacher_oof_trace'])


def test_historical_teacher_requires_real_named_features(data):
    with pytest.raises(ValueError, match='ALL_FEATURES'):
        learners.fit_predict(dict(family='residual_mlp', teacher_kind='v16_components', epochs=1), *data)
