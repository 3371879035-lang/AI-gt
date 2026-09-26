"""Small orchestration contracts; no real experiment training or daemon launch."""
import importlib.util
from pathlib import Path
import sys
import types

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location('night_runner_contract_module', Path(__file__).parents[1] / 'runner.py')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def test_current_baseline_cache_is_actual_time_residual(monkeypatch, tmp_path):
    monkeypatch.setattr(runner, 'RUN', tmp_path)
    protocol = runner.prepare('2099-09-27T08:00:00+08:00')
    assert protocol['baseline_version'] == 'MDV2_TimeResidual_322'
    assert protocol['baseline_official_score'] == 96.4825
    assert len(protocol['fold_tasks']) == 4
    for fold in protocol['fold_tasks']:
        assert runner.sha(fold['path']) == fold['sha256']
        assert runner.sha(fold['source_prediction']) == fold['source_sha256']
        with np.load(fold['path']) as copied, np.load(fold['source_prediction']) as original:
            np.testing.assert_array_equal(copied['pred'], original['pred'])
            np.testing.assert_array_equal(copied['valid'], original['valid'])
            assert set(copied['train']).isdisjoint(copied['valid'])
            assert len(copied['pred']) == len(copied['valid'])
            assert np.isfinite(copied['pred']).all()


def test_negative_branch_feedback_retains_progress(monkeypatch, tmp_path):
    monkeypatch.setattr(runner, 'RUN', tmp_path)
    parent = {'id': 'parent', 'phase': 'development', 'seed': 27,
              'status': 'completed', 'outcome': {'delta_score': -1., 'delta_time': -.8, 'delta_iron': -.2}, 'folds': []}
    child = dict(parent, id='child', parent_id='parent',
                 outcome={'delta_score': -.3, 'delta_time': -.2, 'delta_iron': -.1})
    for r in [parent, child]:
        runner.write(tmp_path / 'jobs' / r['id'] / 'result.json', r)
    runner.write(tmp_path / 'batches' / 'r1.json', {'jobs': ['child']})
    feedback = runner.build_feedback('r1')
    assert feedback['best_candidate_delta'] == -.3
    assert feedback['incumbent_gain'] == 0
    assert np.isclose(feedback['records'][0]['parent_progress']['delta_score'], .7)
    assert feedback['untried_proposal_reward'] is None


@pytest.mark.parametrize('family,module_name', [('shape_additive', 'structural'), ('crossfit_complementarity', 'complementarity')])
def test_worker_fit_sees_only_training_labels_and_isolated_eval_features(monkeypatch, tmp_path, family, module_name):
    monkeypatch.setattr(runner, 'RUN', tmp_path)
    sys.path.insert(0, str(runner.DATA.parent))
    from core import ALL_FEATURES, read_train
    data = read_train(runner.DATA)
    x = data[ALL_FEATURES].to_numpy(float)
    y = data[['tap_iron', 'tap_time_len']].to_numpy(float)
    train, valid = np.arange(20), np.arange(20, 27)
    baseline = np.tile(y[train].mean(axis=0), (len(valid), 1))
    basepath = tmp_path / 'base.npz'
    np.savez_compressed(basepath, train=train, valid=valid, pred=baseline)
    runner.write(tmp_path / 'PROTOCOL.json', {
        'data_hashes': {p.name: runner.sha(p) for p in runner.DATA.glob('train_*.csv')},
        'champion_pointer_sha256': runner.sha(runner.REPO / 'CURRENT_BEST.json'),
        'fold_tasks': [{'fold': 'dev0', 'path': str(basepath), 'sha256': runner.sha(basepath)}]})
    job = {'id': 'contract', 'recipe': {'family': family, 'target_scope': 'time'},
           'phase': 'development', 'seed': 27, 'source_hashes': {}}
    path = tmp_path / 'queue' / 'contract.json'
    runner.write(path, job)
    calls = []

    def fake_fit(recipe, x_train, y_train, x_eval, seed, feature_names):
        # A narrow signature fails immediately if the runner ever passes y_eval.
        np.testing.assert_array_equal(x_train, x[train])
        np.testing.assert_array_equal(y_train, y[train])
        np.testing.assert_array_equal(x_eval, x[valid])
        assert feature_names == ALL_FEATURES and seed == 27
        calls.append(True)
        raw = baseline + [100, 1]
        return raw, {'train_predictions': np.tile(y_train.mean(axis=0), (len(train), 1)),
                     'teacher_eval_predictions': baseline.copy()}

    original_import = runner.importlib.import_module
    monkeypatch.setattr(runner.importlib, 'import_module',
                        lambda name, *a, **kw: types.SimpleNamespace(fit_predict=fake_fit)
                        if name == module_name else original_import(name, *a, **kw))
    outcome = runner.worker(path)
    result = runner.read(tmp_path / 'jobs' / 'contract' / 'result.json')
    assert outcome['status'] == 'completed', result.get('error')
    assert len(calls) == 1
    with np.load(tmp_path / 'jobs' / 'contract' / 'dev0.npz') as a:
        np.testing.assert_array_equal(a['pred'][:, 0], baseline[:, 0])
        np.testing.assert_array_equal(a['pred'][:, 1], baseline[:, 1] + 1)
        np.testing.assert_array_equal(a['raw'][:, 0], baseline[:, 0] + 100)
    assert result['critic']['outer_labels_used_for_training_or_stopping'] is False


def test_source_change_fails_before_fit(monkeypatch, tmp_path):
    monkeypatch.setattr(runner, 'REPO', tmp_path)
    source = tmp_path / 'model.py'
    source.write_text('x = 1\n', encoding='utf-8')
    expected = {'model.py': runner.sha(source)}
    runner.verify_sources(expected)
    source.write_text('x = 2\n', encoding='utf-8')
    try:
        runner.verify_sources(expected)
    except ValueError as error:
        assert 'Frozen source changed' in str(error)
    else:
        raise AssertionError('Changed source was accepted')
