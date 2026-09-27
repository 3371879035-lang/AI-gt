import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


n = load('new_transition', ROOT / 'neural.py')
old = load('old_joint', ROOT.parent / 'structural_dream_20260927_r04/neural.py')


def recipe(transition='reset', factor=1.):
    return dict(family='additive_neural', target_scope='time', target='log',
        input_features=['a', 'b', 'c'], pair_names=[['a', 'b']],
        pair_mode='product_augmented', width=8, depth=2, dropout=0., batch_size=64,
        additive_attention=True, attention_width=8, attention_depth=1,
        attention_graph='declared_pairs', attention_pooling='token_norm',
        main_warmup_epochs=4, freeze_main_after_warmup=False,
        max_epochs=5, min_epochs=3, patience=3,
        optimizer_transition=transition, main_post_warmup_lr_factor=factor)


def data():
    rng = np.random.default_rng(72)
    x = rng.normal(size=(70, 3))
    e = rng.normal(size=(8, 3))
    y = np.exp(np.c_[5 + .1*x[:, 2], 4 + .05*x[:, 0]*x[:, 1]])
    return x, y, e


def test_reset_path_exactly_reproduces_r04_joint():
    x, y, e = data()
    p = recipe()
    previous = {k: v for k, v in p.items() if k not in ('optimizer_transition', 'main_post_warmup_lr_factor')}
    a, ma = n.fit_predict(p, x, y, e, seed=12, feature_names=['a', 'b', 'c'])
    b, mb = old.fit_predict(previous, x, y, e, seed=12, feature_names=['a', 'b', 'c'])
    np.testing.assert_array_equal(a, b)
    assert ma['inner']['curve'] == mb['inner']['curve']
    assert ma['inner']['warmup_curve'] == mb['inner']['warmup_curve']
    assert ma['main_state_after_warmup'] == mb['main_state_after_warmup']
    assert ma['main_state_after_training'] == mb['main_state_after_training']
    assert ma['total_parameters'] == mb['total_parameters']
    assert ma['warmup_main_adam_state_sha256'] != ma['initial_joint_main_adam_state_sha256']


@pytest.mark.parametrize('transition,factor', [('reset', 1.), ('carry_main', 1.), ('carry_main', .1)])
def test_outer_inputs_do_not_affect_fit_or_stopping(transition, factor):
    x, y, e = data()
    p = recipe(transition, factor)
    a, ma = n.fit_predict(p, x, y, e, seed=12, feature_names=['a', 'b', 'c'])
    b, mb = n.fit_predict(p, x, y, np.vstack([e, e*100]), seed=12, feature_names=['a', 'b', 'c'])
    np.testing.assert_allclose(a, b[:len(e)], rtol=0., atol=0.)
    assert ma['inner']['curve'] == mb['inner']['curve']
    assert ma['main_state_after_training'] == mb['main_state_after_training']
    assert ma['main_parameter_drift_l2'] == mb['main_parameter_drift_l2']
    np.testing.assert_array_equal(ma['train_predictions'], mb['train_predictions'])


@pytest.mark.parametrize('factor', [1., .1])
def test_optimizer_reuses_main_state_and_initializes_attention_only(factor):
    x, y, e = data()
    _, m = n.fit_predict(recipe('carry_main', factor), x, y, e, seed=12, feature_names=['a', 'b', 'c'])
    for stage in [m['inner'], m]:
        nrows = len(m['inner_train_indices']) if stage is m['inner'] else len(x)
        nbatches = int(np.ceil(nrows / 64))
        epochs = stage['epochs_executed'] if stage is m['inner'] else stage['post_warmup_epochs']
        assert stage['warmup_main_adam_state_sha256'] == stage['initial_joint_main_adam_state_sha256']
        before = stage['optimizer_main_steps_before_joint']
        assert before['min'] == before['max'] == 4*nbatches
        assert before['parameters_with_state'] > 0
        assert stage['optimizer_attention_steps_before_joint']['max'] == 0
        assert stage['optimizer_main_steps_after_joint']['min'] == (4+epochs)*nbatches
        assert stage['optimizer_attention_steps_after_joint']['max'] == epochs*nbatches
        assert stage['main_post_warmup_lr_factor'] == factor
        assert stage['main_parameter_drift_l2'] >= 0
        assert stage['main_parameter_relative_drift_l2'] >= 0


def test_diagnostics_are_raw_unit_contributions_and_preserve_capacity():
    x, y, e = data()
    metas = []
    for transition, factor in [('reset', 1.), ('carry_main', 1.), ('carry_main', .1)]:
        pred, m = n.fit_predict(recipe(transition, factor), x, y, e, seed=12, feature_names=['a', 'b', 'c'])
        metas.append(m)
        np.testing.assert_allclose(m['attention_eval_contribution_mae'],
            np.abs(pred - m['final_main_eval_predictions']).mean(0))
        np.testing.assert_allclose(m['main_eval_prediction_drift_mae'],
            np.abs(m['final_main_eval_predictions'] - m['main_eval_predictions']).mean(0))
    assert len({m['total_parameters'] for m in metas}) == 1
    assert len({m['main_state_after_warmup'] for m in metas}) == 1


def test_invalid_transitions_rejected():
    bad = [dict(optimizer_transition='unknown'),
           dict(optimizer_transition='carry_main', main_warmup_epochs=0),
           dict(optimizer_transition='carry_main', freeze_main_after_warmup=True),
           dict(main_post_warmup_lr_factor=.1),
           dict(main_post_warmup_lr_factor=0),
           dict(main_post_warmup_lr_factor=np.nan)]
    for patch in bad:
        with pytest.raises(ValueError):
            n.validate_recipe({**recipe(), **patch})
