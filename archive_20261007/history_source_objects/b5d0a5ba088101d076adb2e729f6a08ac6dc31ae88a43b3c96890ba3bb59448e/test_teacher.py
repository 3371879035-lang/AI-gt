"""Cheap contract tests: no MDV2 fitting and no evaluation inputs."""
import importlib.util
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import pytest

SPEC = importlib.util.spec_from_file_location('r22_teacher', Path(__file__).with_name('teacher.py'))
t = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(t)


def fake_teacher(fit, query, names, recipe):
    assert not set(t.TARGETS) & set(query.columns)
    assert not set(fit.sample_id) & set(query.sample_id)
    # Changes whenever a fitted label changes; deterministic for isolation checks.
    return np.full(len(query), fit.tap_time_len.mean()) + query[names[0]].to_numpy() * .01


def setup_repo(tmp_path, monkeypatch, changed_stop=False):
    repo = tmp_path
    home = repo / 'work/agent_dream_20260927_v6'
    home.mkdir(parents=True)
    shutil.copyfile(Path(t.__file__), home / 'teacher.py')
    data = pd.DataFrame({'sample_id': [f'id{i}' for i in range(70)], 'a': np.arange(70.),
                         'b': np.arange(70.) ** 2, 'tap_iron': np.arange(70.) + 40,
                         'tap_time_len': np.arange(70.) + 80})
    if changed_stop:
        ids = np.random.default_rng(260927).permutation(30)[:6]
        data.loc[ids, 'tap_time_len'] += 1000
    monkeypatch.setattr(t, 'read_data', lambda _: (data.copy(), ['a', 'b']))
    for name, rows in [('dev0', list(range(30))), ('dev1', list(range(30, 60)))]:
        p = repo / f'work/structural_dream_20260927_r21_interaction_attention/runs/{name}/PROTOCOL.json'
        p.parent.mkdir(parents=True)
        p.write_text(json.dumps({'fold': {'id': name, 'train': rows, 'valid': list(range(60, 70))}}))
    p = repo / t.RECIPE
    p.parent.mkdir(parents=True)
    p.write_text(json.dumps({'recipe': {'family': 'fake'}}))
    t.freeze(repo)
    return repo, data


def complete(repo):
    for job in sorted((t.home(repo) / 'queue').glob('*.json')):
        t.worker(repo, job, predictor=fake_teacher)
    t.assemble(repo)


def test_22_jobs_are_train_only_complete_and_nonoverlapping(tmp_path, monkeypatch):
    repo, _ = setup_repo(tmp_path, monkeypatch)
    jobs = [t.read(p) for p in (t.home(repo) / 'queue').glob('*.json')]
    assert len(jobs) == 22
    for fold in ('dev0', 'dev1'):
        subset = [j for j in jobs if j['fold'] == fold]
        full = [j for j in subset if j['kind'] == 'full_oof']
        assert sorted(i for j in full for i in j['query_idx']) == list(range(30))
        for j in subset:
            assert not set(j['fit_idx']) & set(j['query_idx'])
            assert set(j['fit_idx'] + j['query_idx']) <= set(range(30))
        for seed in (260927, 260928):
            selected = [j for j in subset if j['seed'] == seed]
            stop = next(j for j in selected if j['kind'] == 'inner_stop')
            assert len(stop['fit_idx']) == 24 and len(stop['query_idx']) == 6
            oof = [j for j in selected if j['kind'] == 'inner_fit_oof']
            assert sorted(i for j in oof for i in j['query_idx']) == sorted(stop['fit_idx'])
            assert all(not set(j['fit_idx']) & set(stop['query_idx']) for j in oof)


def test_inner_stop_labels_cannot_change_any_inner_teacher(tmp_path, monkeypatch):
    packs = []
    for dirname, changed in [('base', False), ('perturbed', True)]:
        repo, data = setup_repo(tmp_path / dirname, monkeypatch, changed)
        complete(repo)
        packs.append(t.load_pack(repo, 'dev0', 260927, data[['a', 'b']].to_numpy()[:30],
                                 data[t.TARGETS].to_numpy()[:30], ['a', 'b'])[0])
    for name in ('inner_fit_oof', 'inner_stop'):
        np.testing.assert_array_equal(packs[0][name], packs[1][name])
    assert not np.array_equal(packs[0]['full_oof'], packs[1]['full_oof'])


def test_pack_rejects_wrong_inputs_seed_features_and_byte_tamper(tmp_path, monkeypatch):
    repo, data = setup_repo(tmp_path, monkeypatch)
    complete(repo)
    x, y = data[['a', 'b']].to_numpy()[:30], data[t.TARGETS].to_numpy()[:30]
    arrays, receipt = t.load_pack(repo, 'dev0', 260927, x, y, ['a', 'b'])
    assert arrays['full_oof'].shape == (30,) and receipt['train_only'] is True
    for xx, yy, names, seed in [(x[::-1], y[::-1], ['a', 'b'], 260927),
                               (x, y + 1, ['a', 'b'], 260927),
                               (x, y, ['b', 'a'], 260927), (x, y, ['a', 'b'], 7)]:
        with pytest.raises((ValueError, FileNotFoundError)):
            t.load_pack(repo, 'dev0', seed, xx, yy, names)
    path = t.home(repo) / 'packs/dev0_260927.npz'
    with path.open('ab') as f:
        f.write(b'tamper')
    with pytest.raises(ValueError, match='hash|changed'):
        t.load_pack(repo, 'dev0', 260927, x, y, ['a', 'b'])


def test_full_oof_prediction_excludes_held_label_and_duplicate_work_refused(tmp_path, monkeypatch):
    repo, data = setup_repo(tmp_path, monkeypatch)
    job_path = next(p for p in (t.home(repo) / 'queue').glob('*.json')
                    if t.read(p)['fold'] == 'dev0' and t.read(p)['kind'] == 'full_oof')
    job = t.read(job_path)
    t.worker(repo, job_path, predictor=fake_teacher)
    out = t.home(repo) / 'jobs' / job['id'] / 'prediction.npy'
    actual = np.load(out)
    expected = data.iloc[job['fit_idx']].tap_time_len.mean() + data.iloc[job['query_idx']].a.to_numpy() * .01
    np.testing.assert_array_equal(actual, expected)
    with pytest.raises(FileExistsError):
        t.worker(repo, job_path, predictor=fake_teacher)
    with pytest.raises(FileExistsError):
        t.freeze(repo)


def test_pack_values_must_match_their_oof_job_predictions(tmp_path, monkeypatch):
    repo, data = setup_repo(tmp_path, monkeypatch)
    complete(repo)
    base = t.home(repo) / 'packs/dev0_260927'
    with np.load(base.with_suffix('.npz')) as z:
        arrays = {k: z[k] for k in z.files}
    arrays['full_oof'] = arrays['full_oof'][::-1].copy()
    np.savez_compressed(base.with_suffix('.npz'), **arrays)
    metadata = t.read(base.with_suffix('.json'))
    metadata['prediction_sha256'] = t.sha(base.with_suffix('.npz'))
    metadata['array_sha256'] = {k: t.ahash(v) for k, v in arrays.items()}
    base.with_suffix('.json').write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match='alignment'):
        t.load_pack(repo, 'dev0', 260927, data[['a', 'b']].to_numpy()[:30],
                    data[t.TARGETS].to_numpy()[:30], ['a', 'b'])


def test_source_mutation_during_fit_prevents_success_receipt(tmp_path, monkeypatch):
    repo, _ = setup_repo(tmp_path, monkeypatch)
    path = next((t.home(repo) / 'queue').glob('*.json'))
    def changing_teacher(*args):
        result = fake_teacher(*args)
        (repo / t.RECIPE).write_text('{}')
        return result
    with pytest.raises(ValueError, match='hash changed'):
        t.worker(repo, path, predictor=changing_teacher)
    assert not (t.home(repo) / 'jobs' / t.read(path)['id'] / 'result.json').exists()
