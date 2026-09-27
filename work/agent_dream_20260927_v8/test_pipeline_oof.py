"""Leakage and immutable-evidence boundaries; synthetic data, no real fitting."""
import importlib.util
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import KFold


@pytest.fixture
def p():
    path = Path(__file__).with_name('pipeline_oof.py')
    assert path.is_file(), 'The train-only deployed pipeline implementation is missing'
    spec = importlib.util.spec_from_file_location('v8_pipeline_oof_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fake_predictor(fit, query, names, recipes):
    # Removing target/ID isolation would let this deliberately strict predictor fail.
    assert not {'tap_iron', 'tap_time_len'} & set(query.columns)
    assert not {'sample_id', 'tap_iron', 'tap_time_len'} & set(names)
    assert set(fit.sample_id).isdisjoint(query.sample_id)
    assert list(fit.columns) == ['sample_id', *names, 'tap_iron', 'tap_time_len']
    x = query[names[0]].to_numpy(float)
    base = np.column_stack([fit.tap_iron.mean() + x * .01,
                            fit.tap_time_len.mean() + x * .02])
    return {'v20y': base, 'residual': base + [7., 8.],
            'product_260927': base + [9., 10.], 'product_260928': base + [11., 12.]}


def setup_repo(p, tmp_path, monkeypatch, changed_query=False):
    repo = tmp_path
    data = pd.DataFrame({'sample_id': [f'id{i}' for i in range(70)],
                         'a': np.arange(70, dtype=float), 'b': np.arange(70, dtype=float) ** 2,
                         'tap_iron': np.arange(70, dtype=float) + 40.,
                         'tap_time_len': np.arange(70, dtype=float) + 80.})
    if changed_query:
        ids = next(KFold(3, shuffle=True, random_state=260927).split(np.arange(30)))[1]
        data.loc[ids, ['tap_iron', 'tap_time_len']] += 1000.
    monkeypatch.setattr(p, 'read_data', lambda _: (data.copy(), ['a', 'b']))
    for relative in p.MODEL_SOURCES:
        path = repo / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('# frozen ancestor fixture\n', encoding='utf-8')
    target = repo / p.SELF
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(p.__file__, target)
    for name in ('train_samples.csv', 'train_features.csv'):
        path = repo / p.V20 / 'data' / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('synthetic fixture only\n', encoding='utf-8')
    for relative, value in [(p.RESIDUAL_RECIPE, {'recipe': {'family': 'residual_mlp'}}),
                            (p.PRODUCT_MANIFEST, {'recipe': {'interaction_kind': 'product_augmented'},
                                                  'seeds': [260927, 260928]})]:
        path = repo / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding='utf-8')
    folds = {'dev0': list(range(30)), 'dev1': list(range(30, 60))}
    jobs = []
    for fold, rows in folds.items():
        for k, (fit, query) in enumerate(KFold(3, shuffle=True, random_state=260927).split(rows)):
            jobs.append(dict(id=f'{fold}_full_oof_None_{k}', fold=fold, kind='full_oof', seed=None,
                             fit_idx=fit.tolist(), query_idx=query.tolist()))
    old = repo / p.TEACHER_ROOT
    old.mkdir(parents=True)
    protocol = dict(folds=folds, jobs=jobs, train_only=True, evaluation_inputs=False,
                    identities={k: p.identity(data.iloc[v], ['a', 'b']) for k, v in folds.items()})
    (old / 'PROTOCOL.json').write_text(json.dumps(protocol), encoding='utf-8')
    ph = p.sha(old / 'PROTOCOL.json')
    hashes = {}
    for job in jobs:
        job_path = old / 'queue' / (job['id'] + '.json')
        job_path.parent.mkdir(exist_ok=True)
        queued = dict(job, protocol_sha256=ph)
        job_path.write_text(json.dumps(queued), encoding='utf-8')
        hashes[job['id']] = p.sha(job_path)
        out = old / 'jobs' / job['id']
        out.mkdir(parents=True)
        d = data.iloc[folds[job['fold']]]
        a = fake_predictor(d.iloc[job['fit_idx']], d.iloc[job['query_idx']].drop(columns=p.TARGETS),
                           ['a', 'b'], {})
        np.save(out / 'prediction.npy', .75 * a['v20y'][:, 1] + .25 * a['residual'][:, 1])
        result = dict(status='completed', protocol_sha256=ph, job=queued,
                      prediction_sha256=p.sha(out / 'prediction.npy'))
        (out / 'result.json').write_text(json.dumps(result), encoding='utf-8')
    (old / 'BATCH.json').write_text(json.dumps(dict(protocol_sha256=ph, job_sha256=hashes)), encoding='utf-8')
    p.freeze(repo)
    return repo, data


def complete(p, repo, predictor=fake_predictor):
    for job in sorted((p.home(repo) / 'queue').glob('*.json')):
        p.worker(repo, job, predictor=predictor)
    return p.assemble(repo)


def test_six_jobs_preserve_old_partition_and_cold_fresh_full_pipeline(p, tmp_path, monkeypatch):
    repo, data = setup_repo(p, tmp_path, monkeypatch)
    protocol = p.read(p.home(repo) / 'PROTOCOL.json')
    assert len(protocol['jobs']) == 6
    assert protocol['jobs'] == p.read(repo / p.TEACHER_ROOT / 'PROTOCOL.json')['jobs']
    result = complete(p, repo)
    assert result['packs'] == 2
    arrays, receipt = p.load_pack(repo, 'dev0')
    assert arrays['final'].shape == (30, 2)
    np.testing.assert_array_equal(arrays['outer_rows'], np.arange(30))
    np.testing.assert_array_equal(arrays['sample_ids'], data.sample_id.to_numpy()[:30])
    assert set(arrays['subfold']) == {0, 1, 2}
    np.testing.assert_array_equal(arrays['mdv2'][:, 0], arrays['v20y'][:, 0])
    np.testing.assert_allclose(arrays['mdv2'][:, 1], arrays['v20y'][:, 1] + 2., atol=1e-12)
    np.testing.assert_allclose(arrays['final'][:, 1], arrays['v20y'][:, 1] + 6.5, atol=1e-12)
    np.testing.assert_array_equal(arrays['final'][:, 0], arrays['v20y'][:, 0])
    assert receipt['mdv2_time_comparison']['passed'] is True
    assert receipt['train_only'] is True


def test_query_labels_cannot_change_that_query_predictions(p, tmp_path, monkeypatch):
    predictions = []
    for name, changed in [('base', False), ('perturbed', True)]:
        repo, _ = setup_repo(p, tmp_path / name, monkeypatch, changed)
        job = p.home(repo) / 'queue/dev0_full_oof_None_0.json'
        p.worker(repo, job, predictor=fake_predictor)
        with np.load(p.home(repo) / 'jobs/dev0_full_oof_None_0/prediction.npz') as z:
            predictions.append(z['final'])
    np.testing.assert_array_equal(*predictions)


@pytest.mark.parametrize('bad', ['shape', 'nan', 'zero', 'missing'])
def test_malformed_component_has_no_success_receipt(p, tmp_path, monkeypatch, bad):
    repo, _ = setup_repo(p, tmp_path, monkeypatch)
    def broken(*args):
        out = fake_predictor(*args)
        if bad == 'shape': out['v20y'] = out['v20y'][:, 1]
        if bad == 'nan': out['residual'][0, 0] = np.nan
        if bad == 'zero': out['product_260927'][0, 1] = 0.
        if bad == 'missing': del out['product_260928']
        return out
    job = p.home(repo) / 'queue/dev0_full_oof_None_0.json'
    with pytest.raises(ValueError): p.worker(repo, job, predictor=broken)
    assert not (p.home(repo) / 'jobs/dev0_full_oof_None_0/result.json').exists()


@pytest.mark.parametrize('which', ['source', 'data', 'protocol', 'job'])
def test_midfit_mutation_is_detected_before_success(p, tmp_path, monkeypatch, which):
    repo, _ = setup_repo(p, tmp_path, monkeypatch)
    job = p.home(repo) / 'queue/dev0_full_oof_None_0.json'
    paths = {'source': repo / p.MODEL_SOURCES[0], 'data': repo / p.V20 / 'data/train_features.csv',
             'protocol': p.home(repo) / 'PROTOCOL.json', 'job': job}
    def mutation(*args):
        out = fake_predictor(*args)
        with paths[which].open('a', encoding='utf-8') as stream: stream.write(' ')
        return out
    with pytest.raises(ValueError, match='hash|changed'):
        p.worker(repo, job, predictor=mutation)
    assert not (p.home(repo) / 'jobs/dev0_full_oof_None_0/result.json').exists()


def test_immutable_outputs_and_missing_coverage(p, tmp_path, monkeypatch):
    repo, _ = setup_repo(p, tmp_path, monkeypatch)
    job = p.home(repo) / 'queue/dev0_full_oof_None_0.json'
    p.worker(repo, job, predictor=fake_predictor)
    with pytest.raises(FileExistsError): p.worker(repo, job, predictor=fake_predictor)
    with pytest.raises(FileExistsError): p.freeze(repo)
    with pytest.raises((ValueError, FileNotFoundError)): p.assemble(repo)
    assert not (p.home(repo) / 'packs').exists()


def test_mdv2_contradiction_fails_and_leaves_explicit_tolerance_report(p, tmp_path, monkeypatch):
    repo, _ = setup_repo(p, tmp_path, monkeypatch)
    def changed(*args):
        out = fake_predictor(*args)
        out['residual'] += 1.
        return out
    with pytest.raises(ValueError, match='MDV2'):
        complete(p, repo, changed)
    report = p.read(p.home(repo) / 'MDV2_COMPARISON.json')
    assert report['passed'] is False
    assert report['atol'] == 1e-9 and report['rtol'] == 1e-9
    assert report['folds']['dev0']['max_abs_difference'] > .2
    assert not (p.home(repo) / 'packs').exists()


def test_tampered_pack_cannot_be_resealed_out_of_alignment(p, tmp_path, monkeypatch):
    repo, _ = setup_repo(p, tmp_path, monkeypatch)
    complete(p, repo)
    base = p.home(repo) / 'packs/dev0'
    with np.load(base.with_suffix('.npz')) as z: arrays = {k: z[k] for k in z.files}
    for key in p.COMPONENTS: arrays[key] = arrays[key][::-1].copy()
    np.savez_compressed(base.with_suffix('.npz'), **arrays)
    meta = p.read(base.with_suffix('.json'))
    meta['prediction_sha256'] = p.sha(base.with_suffix('.npz'))
    meta['array_sha256'] = {k: p.ahash(v) for k, v in arrays.items()}
    base.with_suffix('.json').write_text(json.dumps(meta), encoding='utf-8')
    with pytest.raises(ValueError, match='alignment|hash'):
        p.load_pack(repo, 'dev0')


def test_overlap_or_duplicate_full_oof_jobs_rejected(p):
    jobs = p.make_jobs({'dev0': list(range(12))})
    jobs[0]['fit_idx'].append(jobs[0]['query_idx'][0])
    with pytest.raises(ValueError): p.validate_jobs({'dev0': list(range(12))}, jobs)
    with pytest.raises(ValueError): p.validate_jobs({'dev0': list(range(12))}, jobs[:1] * 3)


def test_forbidden_feature_and_query_origin_rejected(p, tmp_path, monkeypatch):
    repo, data = setup_repo(p, tmp_path, monkeypatch)
    monkeypatch.setattr(p, 'read_data', lambda _: (data, ['a', 'b', 'sample_id']))
    job = p.home(repo) / 'queue/dev0_full_oof_None_0.json'
    with pytest.raises(ValueError, match='feature|identity'):
        p.worker(repo, job, predictor=fake_predictor)


def test_run_uses_public_resource_scheduler_without_process_cap(p, tmp_path, monkeypatch):
    repo, _ = setup_repo(p, tmp_path, monkeypatch)
    class Scheduler:
        @staticmethod
        def execute_jobs(jobs, run_dir):
            assert len(jobs) == 6
            assert all(j['threads'] == 1 and j['estimate_gib'] > 0 for j in jobs)
            assert all(j['command'][1:4] == ['-X', 'utf8', '-B'] for j in jobs)
            assert Path(run_dir) == p.home(repo) / 'scheduler'
            return {'status': 'test_resource_dispatch'}
    monkeypatch.setattr(p, 'load_module', lambda *args: Scheduler)
    assert p.run(repo)['status'] == 'test_resource_dispatch'


def test_real_adapter_passes_only_fit_labels_and_frozen_seeds(p, tmp_path, monkeypatch):
    """Catch caller/seed/recipe errors hidden by injecting the whole predictor."""
    names = ['a', 'b']
    fit = pd.DataFrame({'sample_id': ['f0', 'f1', 'f2'], 'a': [1., 2., 3.],
                        'b': [4., 5., 6.], 'tap_iron': [10., 11., 12.],
                        'tap_time_len': [20., 21., 22.]})
    query = pd.DataFrame({'sample_id': ['q0', 'q1'], 'a': [7., 8.], 'b': [9., 10.]})
    observed = []
    class V20:
        def fit(self, frame):
            pd.testing.assert_frame_equal(frame, fit)
            return self
        def predict(self, frame):
            assert list(frame.columns) == names
            np.testing.assert_array_equal(frame.to_numpy(), [[7., 9.], [8., 10.]])
            return np.full((len(frame), 2), 100.)
    def fit_predict(recipe, x, y, xq, seed, feature_names):
        observed.append((recipe['token'], seed))
        assert feature_names == names
        np.testing.assert_array_equal(x, [[1., 4.], [2., 5.], [3., 6.]])
        np.testing.assert_array_equal(y, [[10., 20.], [11., 21.], [12., 22.]])
        np.testing.assert_array_equal(xq, [[7., 9.], [8., 10.]])
        return np.full((len(xq), 2), seed - 260800.), {}
    modules = {'core': SimpleNamespace(ALL_FEATURES=names), 'v20y_model': SimpleNamespace(V20Y=V20),
               '_v8_pipeline_residual': SimpleNamespace(fit_predict=fit_predict),
               '_v8_pipeline_product': SimpleNamespace(fit_predict=fit_predict)}
    def loader(name, path):
        module = modules.get(name, SimpleNamespace())
        monkeypatch.setitem(sys.modules, name, module)
        return module
    monkeypatch.setattr(p, 'load_module', loader)
    result = p.deployed_components(tmp_path, fit, query, names,
                                   {'residual': {'token': 'residual'}, 'product': {'token': 'product'}})
    assert observed == [('residual', 260926), ('product', 260927), ('product', 260928)]
    actual = p.compose(result, 2)
    np.testing.assert_array_equal(actual['final'], [[100., 117.], [100., 117.]])
