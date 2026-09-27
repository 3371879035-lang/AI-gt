"""Immutable, training-only MDV2 cross-fit caches for R22 objective research."""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
import numpy as np
from sklearn.model_selection import KFold

TARGETS = ['tap_iron', 'tap_time_len']
SEEDS = (260927, 260928)
RECIPE = 'work/massdream_rrsi_v2_20260926/runs/cpu_v2_01/jobs/r02_1_6520a7e7ad0e/result.json'
SCHEDULER = 'work/structural_dream_20260927/resource_scheduler.py'
V20 = 'work/v20y_final_20260926'


def home(repo): return Path(repo) / 'work/agent_dream_20260927_v6/teachers'
def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def digest(value): return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
def ahash(array):
    a = np.ascontiguousarray(array)
    return hashlib.sha256(str(a.dtype).encode() + str(a.shape).encode() + a.tobytes()).hexdigest()


def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as f:
        json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)


def load_module(name, path):
    path = Path(path).resolve()
    if name in sys.modules:
        if Path(sys.modules[name].__file__).resolve() != path:
            raise ValueError('Module source changed: ' + name)
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def read_data(repo):
    source = Path(repo) / V20
    sys.path.insert(0, str(source))
    core = load_module('core', source / 'core.py')
    return core.read_train(source / 'data'), list(core.ALL_FEATURES)


def split_indices(n, seed):
    order = np.random.default_rng(seed).permutation(n)
    n_stop = max(1, math.ceil(n * .2))
    return order[n_stop:], order[:n_stop]


def make_jobs(folds):
    jobs = []
    for fold, rows in folds.items():
        n = len(rows)
        if n < 8 or len(set(rows)) != n or any(type(i) is not int or i < 0 for i in rows):
            raise ValueError('Invalid training rows')
        def add(kind, seed, k, fit, query):
            jobs.append(dict(id=f'{fold}_{kind}_{seed}_{k}', fold=fold, kind=kind,
                             seed=seed, fit_idx=list(map(int, fit)), query_idx=list(map(int, query))))
        def oof(kind, seed, indices):
            for k, (fit, query) in enumerate(KFold(3, shuffle=True, random_state=260927).split(indices)):
                add(kind, seed, k, indices[fit], indices[query])
        oof('full_oof', None, np.arange(n))
        for seed in SEEDS:
            fit, stop = split_indices(n, seed)
            oof('inner_fit_oof', seed, fit)
            add('inner_stop', seed, 0, fit, stop)
    return jobs


def identity(data, names):
    return dict(x_sha256=ahash(data[names].to_numpy(float)), y_sha256=ahash(data[TARGETS].to_numpy(float)),
                feature_names=names, sample_ids_sha256=digest(data.sample_id.astype(str).tolist()), n=len(data))


def freeze(repo, folds=('dev0', 'dev1')):
    repo = Path(repo).resolve(); root = home(repo)
    if root.exists(): raise FileExistsError('Teacher cache directory exists')
    data, names = read_data(repo)
    if set(names) & set(TARGETS + ['sample_id']): raise ValueError('Forbidden teacher feature')
    paths = [repo / RECIPE, repo / 'work/agent_dream_20260927_v6/teacher.py']
    rows, identities = {}, {}
    for fold in folds:
        p = repo / f'work/structural_dream_20260927_r21_interaction_attention/runs/{fold}/PROTOCOL.json'
        f = read(p)['fold']; rows[fold] = f['train']; paths.append(p)
        if set(f['train']) & set(f['valid']): raise ValueError('Outer fold overlap')
        identities[fold] = identity(data.iloc[f['train']], names)
    for directory in (V20, 'work/massdream_rrsi_v2_20260926'):
        paths.extend((repo / directory).glob('*.py'))
    paths.extend((repo / V20 / 'data').glob('train_*.csv'))
    if (repo / SCHEDULER).exists(): paths.append(repo / SCHEDULER)
    hashes = {p.relative_to(repo).as_posix(): sha(p) for p in paths}
    jobs = make_jobs(rows)
    protocol = dict(version=1, train_only=True, folds=rows, identities=identities, seeds=list(SEEDS),
                    jobs=jobs, source_and_input_sha256=hashes, recipe=read(repo / RECIPE)['recipe'],
                    teacher='Time = .75*V20Y + .25*fixed residual; residual seed=260926',
                    inner_fraction=.2, kfold_seed=260927, evaluation_inputs=False)
    root.mkdir(parents=True)
    for relative in hashes:
        target = root / 'source_snapshot' / relative; target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(repo / relative, target)
    write(root / 'PROTOCOL.json', protocol)
    ph = sha(root / 'PROTOCOL.json'); queue = []
    for job in jobs:
        p = root / 'queue' / (job['id'] + '.json'); write(p, dict(job, protocol_sha256=ph))
        queue.append(dict(id=job['id'], command=[r'D:\python\python.exe',
                     str(repo / 'work/agent_dream_20260927_v6/teacher.py'), 'worker', '--repo', str(repo), '--job', str(p)],
                     cwd=str(repo), threads=1, estimate_gib=2., resource_group='r22_mdv2_teacher',
                     timeout_seconds=7200))
    write(root / 'BATCH.json', dict(protocol_sha256=ph, scheduler_jobs=queue,
          job_sha256={j['id']: sha(root / 'queue' / (j['id'] + '.json')) for j in jobs}))
    return dict(jobs=len(jobs), protocol_sha256=ph, root=str(root))


def checked_protocol(repo):
    repo = Path(repo); root = home(repo); p = read(root / 'PROTOCOL.json'); batch = read(root / 'BATCH.json')
    if sha(root / 'PROTOCOL.json') != batch['protocol_sha256']: raise ValueError('Protocol hash changed')
    if p['jobs'] != make_jobs(p['folds']) or p['seeds'] != list(SEEDS) or not p['train_only']:
        raise ValueError('OOF isolation/coverage changed')
    for relative, expected in p['source_and_input_sha256'].items():
        if sha(repo / relative) != expected or sha(root / 'source_snapshot' / relative) != expected:
            raise ValueError('Source/input hash changed: ' + relative)
    for job in p['jobs']:
        path = root / 'queue' / (job['id'] + '.json')
        if sha(path) != batch['job_sha256'][job['id']] or read(path) != dict(job, protocol_sha256=batch['protocol_sha256']):
            raise ValueError('Job identity changed')
    return p, batch['protocol_sha256']


def mdv2(fit, query, names, recipe):
    """Exact fresh_mdv2 caller formula; fit labels never reach query."""
    repo = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repo / V20))
    main_class = load_module('v20y_model', repo / V20 / 'v20y_model.py').V20Y
    residual = load_module('_r22_residual', repo / 'work/massdream_rrsi_v2_20260926/learners.py')
    parent = main_class().fit(fit.copy()).predict(query.copy())
    raw, _ = residual.fit_predict(recipe, fit[names].to_numpy(float), fit[TARGETS].to_numpy(float),
                                  query[names].to_numpy(float), seed=260926, feature_names=names)
    return .75 * np.asarray(parent)[:, 1] + .25 * np.asarray(raw)[:, 1]


def worker(repo, job_path, predictor=None):
    from threadpoolctl import threadpool_limits
    repo = Path(repo); root = home(repo); p, ph = checked_protocol(repo); job = read(job_path)
    expected = next((j for j in p['jobs'] if j['id'] == job['id']), None)
    if job != dict(expected or {}, protocol_sha256=ph): raise ValueError('Unknown job')
    out = root / 'jobs' / job['id']; out.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter(); data, names = read_data(repo)
    data = data.iloc[p['folds'][job['fold']]].copy()
    if identity(data, names) != p['identities'][job['fold']]: raise ValueError('Data identity changed')
    fit = data.iloc[job['fit_idx']].copy(); query = data.iloc[job['query_idx']].drop(columns=TARGETS).copy()
    with threadpool_limits(limits=1):
        prediction = np.asarray((predictor or mdv2)(fit, query, names, p['recipe']), dtype=float)
    if prediction.shape != (len(query),) or not np.isfinite(prediction).all() or (prediction <= 0).any():
        raise ValueError('Invalid teacher prediction')
    checked_protocol(repo)
    np.save(out / 'prediction.npy', prediction, allow_pickle=False)
    record = dict(id=job['id'], status='completed', protocol_sha256=ph, job=job,
                  prediction_sha256=sha(out / 'prediction.npy'), fit_identity=identity(fit, names),
                  query_rows_sha256=digest(query.sample_id.astype(str).tolist()),
                  query_x_sha256=ahash(query[names].to_numpy(float)), source_pre_sha256=p['source_and_input_sha256'],
                  source_post_sha256=p['source_and_input_sha256'], elapsed_seconds=time.perf_counter() - start)
    write(out / 'result.json', record)
    return record


def job_prediction(repo, job, ph):
    root = home(repo); out = root / 'jobs' / job['id']; r = read(out / 'result.json')
    if r['status'] != 'completed' or r['protocol_sha256'] != ph or r['job'] != dict(job, protocol_sha256=ph):
        raise ValueError('Teacher job provenance changed')
    if sha(out / 'prediction.npy') != r['prediction_sha256']: raise ValueError('Prediction hash changed')
    a = np.load(out / 'prediction.npy', allow_pickle=False)
    if a.shape != (len(job['query_idx']),) or not np.isfinite(a).all() or (a <= 0).any():
        raise ValueError('Teacher coverage invalid')
    return a, dict(id=job['id'], result_sha256=sha(out / 'result.json'), prediction_sha256=r['prediction_sha256'])


def assemble(repo):
    root = home(repo); p, ph = checked_protocol(repo)
    if (root / 'packs').exists(): raise FileExistsError('Packs already exist')
    results = {j['id']: job_prediction(repo, j, ph) for j in p['jobs']}
    for fold, rows in p['folds'].items():
        for seed in SEEDS:
            fit, stop = split_indices(len(rows), seed)
            full, inner, stop_pred = (np.full(len(rows), np.nan) for _ in range(3))
            destinations = dict(full_oof=full, inner_fit_oof=inner, inner_stop=stop_pred)
            receipts = []
            for j in p['jobs']:
                if j['fold'] != fold or j['seed'] not in (None, seed): continue
                value, receipt = results[j['id']]; target = destinations[j['kind']]
                if np.isfinite(target[j['query_idx']]).any(): raise ValueError('Duplicate query coverage')
                target[j['query_idx']] = value; receipts.append(receipt)
            arrays = dict(full_oof=full, inner_fit_oof=inner[fit], inner_stop=stop_pred[stop],
                          inner_fit_idx=fit, inner_stop_idx=stop, outer_rows=np.array(rows, dtype=np.int64))
            if any(not np.isfinite(a).all() for a in arrays.values()): raise ValueError('Missing teacher coverage')
            base = root / 'packs' / f'{fold}_{seed}'; base.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(base.with_suffix('.npz'), **arrays)
            write(base.with_suffix('.json'), dict(fold=fold, seed=seed, train_only=True, protocol_sha256=ph,
                  identity=p['identities'][fold], prediction_sha256=sha(base.with_suffix('.npz')),
                  array_sha256={k: ahash(v) for k, v in arrays.items()}, jobs=receipts))
    checked_protocol(repo)
    return dict(packs=len(p['folds']) * len(SEEDS))


def load_pack(repo, fold, seed, x, y, feature_names):
    """Input is original outer-training arrays only; no evaluation argument exists."""
    p, ph = checked_protocol(repo)
    if seed not in SEEDS or fold not in p['folds']: raise ValueError('Unknown fold/seed')
    base = home(repo) / 'packs' / f'{fold}_{seed}'; m = read(base.with_suffix('.json'))
    ident = p['identities'][fold]
    if (m['fold'], m['seed'], m['protocol_sha256'], m['identity']) != (fold, seed, ph, ident):
        raise ValueError('Pack identity changed')
    if ahash(x) != ident['x_sha256'] or ahash(y) != ident['y_sha256'] or list(feature_names) != ident['feature_names']:
        raise ValueError('Training data/order/features changed')
    if sha(base.with_suffix('.npz')) != m['prediction_sha256']: raise ValueError('Pack byte hash changed')
    with np.load(base.with_suffix('.npz'), allow_pickle=False) as z: arrays = {k: z[k] for k in z.files}
    if {k: ahash(v) for k, v in arrays.items()} != m['array_sha256']: raise ValueError('Array hashes changed')
    fit, stop = split_indices(len(x), seed)
    if (set(arrays) != {'full_oof', 'inner_fit_oof', 'inner_stop', 'inner_fit_idx', 'inner_stop_idx', 'outer_rows'}
        or not np.array_equal(arrays['inner_fit_idx'], fit) or not np.array_equal(arrays['inner_stop_idx'], stop)
        or not np.array_equal(arrays['outer_rows'], p['folds'][fold])): raise ValueError('Row identity changed')
    jobs = [j for j in p['jobs'] if j['fold'] == fold and j['seed'] in (None, seed)]
    receipts = []
    for j in jobs:
        value, receipt = job_prediction(repo, j, ph); receipts.append(receipt)
        positions = np.arange(len(x)) if j['kind'] == 'full_oof' else fit if j['kind'] == 'inner_fit_oof' else stop
        target = arrays[j['kind']]
        if target.shape != (len(positions),) or not np.array_equal(
                target[[int(np.flatnonzero(positions == i)[0]) for i in j['query_idx']]], value):
            raise ValueError('Pack/job OOF alignment changed')
    if m['jobs'] != receipts: raise ValueError('OOF receipts changed')
    return arrays, dict(m, pack_identity=digest(m), source_and_input_sha256=p['source_and_input_sha256'])


def run(repo):
    checked_protocol(repo)
    scheduler = load_module('_r22_teacher_scheduler', Path(repo) / SCHEDULER)
    return scheduler.execute_jobs(read(home(repo) / 'BATCH.json')['scheduler_jobs'], home(repo) / 'scheduler')


if __name__ == '__main__':
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[key] = '1'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('freeze', 'worker', 'run', 'assemble'))
    parser.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    result = worker(args.repo, args.job) if args.action == 'worker' else globals()[args.action](args.repo)
    print(json.dumps(result, ensure_ascii=False))
