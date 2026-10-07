"""Fresh train-only crossfits of the complete deployed Iron/Time pipeline.

The old six FULL_OOF jobs supply row identities and a numerical MDV2 check only.
Every component is freshly fitted. No test CSV or outer-validation row is used.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np
from sklearn.model_selection import KFold

TARGETS = ['tap_iron', 'tap_time_len']
SEEDS = (260927, 260928)
SELF = 'work/agent_dream_20260927_v8/pipeline_oof.py'
V20 = 'work/v20y_final_20260926'
RESIDUAL = 'work/massdream_rrsi_v2_20260926/learners.py'
RESIDUAL_RECIPE = 'work/massdream_rrsi_v2_20260926/runs/cpu_v2_01/jobs/r02_1_6520a7e7ad0e/result.json'
PRODUCT = 'work/structural_dream_20260927_r03_confirm/distribution.py'
PRODUCT_MANIFEST = 'work/structural_dream_20260927_r03_submission/MANIFEST.json'
SCHEDULER = 'work/structural_dream_20260927/resource_scheduler.py'
TEACHER_ROOT = 'work/agent_dream_20260927_v6/teachers'
MODEL_SOURCES = tuple(f'{V20}/{n}.py' for n in ('core', 'additive', 'v16_pipeline', 'v17_pipeline', 'v20y_model')) + (RESIDUAL, PRODUCT, SCHEDULER)
RAW_COMPONENTS = ('v20y', 'residual', 'product_260927', 'product_260928')
COMPONENTS = RAW_COMPONENTS + ('product_mean', 'mdv2', 'final')
ATOL = RTOL = 1e-9


def home(repo, output=None):
    return Path(output).resolve() if output is not None else Path(repo).resolve() / 'work/agent_dream_20260927_v8/pipeline_cache'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def ahash(array):
    a = np.ascontiguousarray(array)
    if a.dtype.hasobject:
        raise ValueError('Object arrays cannot be frozen')
    return hashlib.sha256(str(a.dtype).encode() + str(a.shape).encode() + a.tobytes()).hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def save_arrays(path, arrays):
    with Path(path).open('xb') as stream:
        np.savez_compressed(stream, **arrays)


def load_module(name, path):
    path = Path(path).resolve()
    if name in sys.modules:
        if Path(sys.modules[name].__file__).resolve() != path:
            raise ValueError('Module source changed: ' + name)
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def read_data(repo):
    source = Path(repo).resolve() / V20
    sys.path.insert(0, str(source)) if str(source) not in sys.path else None
    core = load_module('core', source / 'core.py')
    return core.read_train(source / 'data'), list(core.ALL_FEATURES)


def identity(data, names):
    if not names or len(set(names)) != len(names) or set(names) & set(TARGETS + ['sample_id']):
        raise ValueError('Forbidden or duplicate feature names')
    ids = data.sample_id.astype(str).tolist()
    if len(set(ids)) != len(ids) or any(not value.strip() for value in ids):
        raise ValueError('Duplicate or empty sample IDs')
    x, y = data[names].to_numpy(float), data[TARGETS].to_numpy(float)
    if not np.isfinite(x).all() or not np.isfinite(y).all() or (y <= 0).any():
        raise ValueError('Invalid training data')
    return dict(x_sha256=ahash(x), y_sha256=ahash(y), feature_names=list(names),
                sample_ids_sha256=digest(ids), n=len(data))


def make_jobs(folds):
    jobs = []
    for fold, rows in folds.items():
        if not isinstance(fold, str) or not fold or any(c not in 'abcdefghijklmnopqrstuvwxyz0123456789_' for c in fold):
            raise ValueError('Invalid fold name')
        if len(rows) < 8 or len(set(rows)) != len(rows) or any(type(i) is not int or i < 0 for i in rows):
            raise ValueError('Invalid outer-training rows')
        for k, (fit, query) in enumerate(KFold(3, shuffle=True, random_state=260927).split(rows)):
            jobs.append(dict(id=f'{fold}_full_oof_None_{k}', fold=fold, kind='full_oof', seed=None,
                             fit_idx=fit.tolist(), query_idx=query.tolist()))
    return jobs


def validate_jobs(folds, jobs):
    # Exact equality also rejects overlaps, omissions, duplication, and row reordering.
    if jobs != make_jobs(folds):
        raise ValueError('FULL_OOF isolation/coverage/row layout changed')


def _legacy(repo, teacher_root, data, names):
    root = Path(teacher_root).resolve()
    protocol, batch = read(root / 'PROTOCOL.json'), read(root / 'BATCH.json')
    ph = sha(root / 'PROTOCOL.json')
    if batch['protocol_sha256'] != ph or protocol.get('train_only') is not True or protocol.get('evaluation_inputs') is not False:
        raise ValueError('Old teacher protocol identity changed')
    folds = {key: protocol['folds'][key] for key in ('dev0', 'dev1')}
    jobs = [j for j in protocol['jobs'] if j['kind'] == 'full_oof' and j['fold'] in folds]
    validate_jobs(folds, jobs)
    files = [root / 'PROTOCOL.json', root / 'BATCH.json']
    for fold, rows in folds.items():
        if max(rows) >= len(data) or identity(data.iloc[rows], names) != protocol['identities'][fold]:
            raise ValueError('Old teacher training identity changed')
    for job in jobs:
        queue = root / 'queue' / (job['id'] + '.json')
        out = root / 'jobs' / job['id']
        record = read(out / 'result.json')
        expected = dict(job, protocol_sha256=ph)
        if (sha(queue) != batch['job_sha256'][job['id']] or read(queue) != expected
                or record['status'] != 'completed' or record['protocol_sha256'] != ph or record['job'] != expected
                or sha(out / 'prediction.npy') != record['prediction_sha256']):
            raise ValueError('Old teacher job provenance changed')
        old = np.load(out / 'prediction.npy', allow_pickle=False)
        if old.shape != (len(job['query_idx']),) or not np.isfinite(old).all() or (old <= 0).any():
            raise ValueError('Invalid old FULL_OOF prediction')
        files.extend([queue, out / 'result.json', out / 'prediction.npy'])
    relative = root.relative_to(Path(repo).resolve()).as_posix()
    return folds, jobs, files, relative


def freeze(repo, output=None, teacher_root=None):
    repo = Path(repo).resolve()
    root = home(repo, output)
    if root.exists():
        raise FileExistsError('Pipeline cache directory exists')
    teacher_root = Path(teacher_root).resolve() if teacher_root else repo / TEACHER_ROOT
    data, names = read_data(repo)
    identity(data, names)
    folds, jobs, legacy_files, legacy_relative = _legacy(repo, teacher_root, data, names)
    manifest = read(repo / PRODUCT_MANIFEST)
    if manifest['seeds'] != list(SEEDS):
        raise ValueError('Product deployment seeds changed')
    recipes = dict(residual=read(repo / RESIDUAL_RECIPE)['recipe'], product=manifest['recipe'])
    if recipes['residual'].get('family') != 'residual_mlp' or recipes['product'].get('interaction_kind') != 'product_augmented':
        raise ValueError('Wrong deployed component recipe')
    paths = [repo / relative for relative in (SELF, *MODEL_SOURCES, RESIDUAL_RECIPE, PRODUCT_MANIFEST)]
    paths.extend(repo / V20 / 'data' / name for name in ('train_samples.csv', 'train_features.csv'))
    paths.extend(legacy_files)
    hashes = {path.relative_to(repo).as_posix(): sha(path) for path in paths}
    protocol = dict(version=1, train_only=True, evaluation_inputs=False, folds=folds, jobs=jobs,
                    identities={key: identity(data.iloc[rows], names) for key, rows in folds.items()},
                    recipes=recipes, product_seeds=list(SEEDS), residual_seed=260926,
                    kfold_seed=260927, legacy_root=legacy_relative,
                    source_and_input_sha256=hashes, targets=TARGETS,
                    components=list(COMPONENTS), mdv2_comparison=dict(atol=ATOL, rtol=RTOL),
                    deployment='Iron=V20Y Iron; MDV2 Time=.75 V20Y+.25 fixed residual; final Time=.5 MDV2+.5 Product seed mean',
                    product_inactive_iron='Training-median shape placeholder; not deployed',
                    model_weights_saved=False)
    root.mkdir(parents=True, exist_ok=False)
    for relative in hashes:
        dest = root / 'source_snapshot' / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(repo / relative, dest)
    write(root / 'PROTOCOL.json', protocol)
    ph = sha(root / 'PROTOCOL.json')
    scheduler_jobs, job_hashes = [], {}
    for job in jobs:
        path = root / 'queue' / (job['id'] + '.json')
        write(path, dict(job, protocol_sha256=ph))
        job_hashes[job['id']] = sha(path)
        scheduler_jobs.append(dict(id=job['id'], command=[r'D:\python\python.exe', '-X', 'utf8', '-B',
            str(repo / SELF), 'worker', '--repo', str(repo), '--output', str(root), '--job', str(path)],
            cwd=str(repo), threads=1, estimate_gib=2., resource_group='v8_full_deployed_pipeline', timeout_seconds=7200))
    write(root / 'BATCH.json', dict(protocol_sha256=ph, job_sha256=job_hashes, scheduler_jobs=scheduler_jobs))
    write(root / 'SEAL.json', dict(protocol_sha256=ph, batch_sha256=sha(root / 'BATCH.json')))
    checked_protocol(repo, root)
    return dict(jobs=len(jobs), root=str(root), protocol_sha256=ph)


def checked_protocol(repo, output=None):
    repo = Path(repo).resolve()
    root = home(repo, output)
    seal = read(root / 'SEAL.json')
    if sha(root / 'PROTOCOL.json') != seal['protocol_sha256'] or sha(root / 'BATCH.json') != seal['batch_sha256']:
        raise ValueError('Protocol/batch hash changed')
    p, batch = read(root / 'PROTOCOL.json'), read(root / 'BATCH.json')
    if batch['protocol_sha256'] != seal['protocol_sha256']:
        raise ValueError('Batch protocol hash changed')
    validate_jobs(p['folds'], p['jobs'])
    if (p['train_only'] is not True or p['evaluation_inputs'] is not False or p['targets'] != TARGETS
            or p['product_seeds'] != list(SEEDS) or p['residual_seed'] != 260926
            or p['mdv2_comparison'] != dict(atol=ATOL, rtol=RTOL) or p['components'] != list(COMPONENTS)):
        raise ValueError('Pipeline contract changed')
    for relative, expected in p['source_and_input_sha256'].items():
        if sha(repo / relative) != expected or sha(root / 'source_snapshot' / relative) != expected:
            raise ValueError('Source/input hash changed: ' + relative)
    for job in p['jobs']:
        path = root / 'queue' / (job['id'] + '.json')
        if (sha(path) != batch['job_sha256'][job['id']]
                or read(path) != dict(job, protocol_sha256=seal['protocol_sha256'])):
            raise ValueError('Job identity/hash changed')
    return p, seal['protocol_sha256']


def compose(raw, n):
    if set(raw) != set(RAW_COMPONENTS):
        raise ValueError('Missing or unknown pipeline component')
    arrays = {key: np.asarray(value, dtype=float).copy() for key, value in raw.items()}
    for key, a in arrays.items():
        if a.shape != (n, 2) or not np.isfinite(a).all() or (a <= 0).any():
            raise ValueError('Invalid pipeline prediction: ' + key)
    arrays['product_mean'] = (arrays['product_260927'] + arrays['product_260928']) / 2.
    arrays['mdv2'] = arrays['v20y'].copy()
    arrays['mdv2'][:, 1] = .75 * arrays['v20y'][:, 1] + .25 * arrays['residual'][:, 1]
    arrays['final'] = arrays['mdv2'].copy()
    arrays['final'][:, 1] = .5 * arrays['mdv2'][:, 1] + .5 * arrays['product_mean'][:, 1]
    for key, a in arrays.items():
        if not np.isfinite(a).all() or (a <= 0).any():
            raise ValueError('Invalid pipeline combination: ' + key)
    return arrays


def deployed_components(repo, fit, query, names, recipes):
    """All preprocessing and epoch selection see supplied fit rows only."""
    if set(TARGETS) & set(query.columns) or set(names) & set(TARGETS + ['sample_id']):
        raise ValueError('Forbidden query target or ID feature')
    source = Path(repo).resolve() / V20
    sys.path.insert(0, str(source)) if str(source) not in sys.path else None
    # Ancestors use ordinary imports; explicitly pin their origins before use.
    for name in ('core', 'additive', 'v16_pipeline', 'v17_pipeline', 'v20y_model'):
        load_module(name, source / (name + '.py'))
    core = sys.modules['core']
    if list(names) != list(core.ALL_FEATURES):
        raise ValueError('Exact historical feature order required')
    residual = load_module('_v8_pipeline_residual', Path(repo) / RESIDUAL)
    product = load_module('_v8_pipeline_product', Path(repo) / PRODUCT)
    x, y, xq = fit[names].to_numpy(float), fit[TARGETS].to_numpy(float), query[names].to_numpy(float)
    # V20Y keeps its historical fit interface; only declared feature columns enter models.
    v20y = sys.modules['v20y_model'].V20Y().fit(fit.copy()).predict(query[names].copy())
    raw, _ = residual.fit_predict(recipes['residual'], x, y, xq, seed=260926, feature_names=names)
    results = dict(v20y=v20y, residual=raw)
    for seed in SEEDS:
        pred, _ = product.fit_predict(recipes['product'], x, y, xq, seed=seed, feature_names=names)
        results[f'product_{seed}'] = pred
    return results


def worker(repo, job_path, predictor=None, output=None):
    from threadpoolctl import threadpool_limits
    repo, root = Path(repo).resolve(), home(repo, output)
    p, ph = checked_protocol(repo, root)
    job = read(job_path)
    expected = next((j for j in p['jobs'] if j['id'] == job.get('id')), None)
    if job != dict(expected or {}, protocol_sha256=ph):
        raise ValueError('Unknown job')
    if Path(job_path).resolve() != (root / 'queue' / (job['id'] + '.json')).resolve():
        raise ValueError('Unknown job origin')
    data, names = read_data(repo)
    fold = data.iloc[p['folds'][job['fold']]].copy()
    if identity(fold, names) != p['identities'][job['fold']]:
        raise ValueError('Training data identity changed')
    fit = fold.iloc[job['fit_idx']][['sample_id', *names, *TARGETS]].copy()
    query = fold.iloc[job['query_idx']].drop(columns=TARGETS)[['sample_id', *names]].copy()
    if set(fit.sample_id.astype(str)) & set(query.sample_id.astype(str)):
        raise ValueError('Fit/query sample overlap')
    out = root / 'jobs' / job['id']
    out.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    with threadpool_limits(limits=1):
        raw = (predictor(fit, query, names, p['recipes']) if predictor is not None
               else deployed_components(repo, fit, query, names, p['recipes']))
        arrays = compose(raw, len(query))
    checked_protocol(repo, root)
    arrays.update(query_idx=np.asarray(job['query_idx'], dtype=np.int64),
                  outer_rows=np.asarray(p['folds'][job['fold']], dtype=np.int64)[job['query_idx']],
                  sample_ids=np.asarray(query.sample_id.astype(str).tolist(), dtype=str),
                  subfold=np.full(len(query), int(job['id'].rsplit('_', 1)[1]), dtype=np.int64))
    save_arrays(out / 'prediction.npz', arrays)
    checked_protocol(repo, root)
    record = dict(id=job['id'], status='completed', train_only=True, protocol_sha256=ph, job=job,
                  prediction_sha256=sha(out / 'prediction.npz'), array_sha256={k: ahash(v) for k, v in arrays.items()},
                  fit_identity=identity(fit, names), query_rows_sha256=digest(query.sample_id.astype(str).tolist()),
                  query_x_sha256=ahash(query[names].to_numpy(float)),
                  source_pre_sha256=p['source_and_input_sha256'], source_post_sha256=p['source_and_input_sha256'],
                  elapsed_seconds=time.perf_counter() - start)
    write(out / 'result.json', record)
    return dict(id=job['id'], status='completed', elapsed_seconds=record['elapsed_seconds'], output=str(out))


def _job_arrays(repo, root, p, ph, job, data, names):
    out = root / 'jobs' / job['id']
    record = read(out / 'result.json')
    if (record['status'] != 'completed' or record['protocol_sha256'] != ph
            or record['job'] != dict(job, protocol_sha256=ph)
            or record['source_pre_sha256'] != p['source_and_input_sha256']
            or record['source_post_sha256'] != p['source_and_input_sha256']
            or sha(out / 'prediction.npz') != record['prediction_sha256']):
        raise ValueError('Pipeline job provenance/hash changed')
    with np.load(out / 'prediction.npz', allow_pickle=False) as z:
        arrays = {key: z[key] for key in z.files}
    if {k: ahash(v) for k, v in arrays.items()} != record['array_sha256']:
        raise ValueError('Pipeline array hash changed')
    fold = data.iloc[p['folds'][job['fold']]]
    query = fold.iloc[job['query_idx']]
    if (identity(fold.iloc[job['fit_idx']], names) != record['fit_identity']
            or digest(query.sample_id.astype(str).tolist()) != record['query_rows_sha256']
            or ahash(query[names].to_numpy(float)) != record['query_x_sha256']):
        raise ValueError('Pipeline fit/query identity changed')
    expected = compose({key: arrays[key] for key in RAW_COMPONENTS}, len(query))
    expected.update(query_idx=np.asarray(job['query_idx'], dtype=np.int64),
                    outer_rows=np.asarray(p['folds'][job['fold']], dtype=np.int64)[job['query_idx']],
                    sample_ids=np.asarray(query.sample_id.astype(str).tolist(), dtype=str),
                    subfold=np.full(len(query), int(job['id'].rsplit('_', 1)[1]), dtype=np.int64))
    if set(arrays) != set(expected) or any(not np.array_equal(arrays[k], v) for k, v in expected.items()):
        raise ValueError('Pipeline job combination/row alignment changed')
    return arrays, dict(id=job['id'], result_sha256=sha(out / 'result.json'), prediction_sha256=record['prediction_sha256'])


def _fold_arrays(repo, root, p, ph, fold, data, names):
    rows = p['folds'][fold]
    if identity(data.iloc[rows], names) != p['identities'][fold]:
        raise ValueError('Training data identity changed')
    arrays = {key: np.full((len(rows), 2), np.nan) for key in COMPONENTS}
    arrays.update(outer_rows=np.asarray(rows, dtype=np.int64),
                  sample_ids=np.asarray(data.iloc[rows].sample_id.astype(str).tolist(), dtype=str),
                  subfold=np.full(len(rows), -1, dtype=np.int64))
    old, covered, receipts = np.full(len(rows), np.nan), np.zeros(len(rows), dtype=bool), []
    for job in p['jobs']:
        if job['fold'] != fold:
            continue
        values, receipt = _job_arrays(repo, root, p, ph, job, data, names)
        q = job['query_idx']
        if covered[q].any():
            raise ValueError('Duplicate query coverage')
        covered[q] = True
        for key in COMPONENTS:
            arrays[key][q] = values[key]
        arrays['subfold'][q] = values['subfold']
        old[q] = np.load(Path(repo) / p['legacy_root'] / 'jobs' / job['id'] / 'prediction.npy', allow_pickle=False)
        receipts.append(receipt)
    if not covered.all() or any(not np.isfinite(arrays[k]).all() for k in COMPONENTS):
        raise ValueError('Missing full OOF coverage')
    delta = np.abs(arrays['mdv2'][:, 1] - old)
    report = dict(passed=bool(np.allclose(arrays['mdv2'][:, 1], old, rtol=RTOL, atol=ATOL)),
                  rows=len(rows), atol=ATOL, rtol=RTOL, max_abs_difference=float(delta.max()),
                  mean_abs_difference=float(delta.mean()), max_relative_difference=float((delta / np.abs(old)).max()))
    return arrays, receipts, report


def assemble(repo, output=None):
    repo, root = Path(repo).resolve(), home(repo, output)
    p, ph = checked_protocol(repo, root)
    if (root / 'packs').exists() or (root / 'MDV2_COMPARISON.json').exists():
        raise FileExistsError('Assembly outputs already exist')
    data, names = read_data(repo)
    folded = {fold: _fold_arrays(repo, root, p, ph, fold, data, names) for fold in p['folds']}
    checked_protocol(repo, root)
    comparison = dict(protocol_sha256=ph, passed=all(value[2]['passed'] for value in folded.values()),
                      atol=ATOL, rtol=RTOL, folds={fold: value[2] for fold, value in folded.items()})
    write(root / 'MDV2_COMPARISON.json', comparison)
    if not comparison['passed']:
        raise ValueError('Fresh MDV2 differs from old fullOOF cache beyond frozen tolerance; see MDV2_COMPARISON.json')
    (root / 'packs').mkdir(exist_ok=False)
    for fold, (arrays, receipts, report) in folded.items():
        base = root / 'packs' / fold
        save_arrays(base.with_suffix('.npz'), arrays)
        write(base.with_suffix('.json'), dict(fold=fold, train_only=True, protocol_sha256=ph,
              identity=p['identities'][fold], prediction_sha256=sha(base.with_suffix('.npz')),
              array_sha256={k: ahash(v) for k, v in arrays.items()}, jobs=receipts,
              mdv2_time_comparison=report, comparison_sha256=sha(root / 'MDV2_COMPARISON.json')))
    checked_protocol(repo, root)
    write(root / 'ASSEMBLED.json', dict(protocol_sha256=ph, packs={fold: sha(root / 'packs' / (fold + '.json')) for fold in p['folds']},
                                       comparison_sha256=sha(root / 'MDV2_COMPARISON.json')))
    return dict(packs=len(folded), root=str(root), mdv2_comparison=comparison)


def load_pack(repo, fold, output=None):
    """Verify immutable artifacts and exact job alignment before exposing a pack."""
    repo, root = Path(repo).resolve(), home(repo, output)
    p, ph = checked_protocol(repo, root)
    if fold not in p['folds']:
        raise ValueError('Unknown fold')
    seal = read(root / 'ASSEMBLED.json')
    base = root / 'packs' / fold
    metadata = read(base.with_suffix('.json'))
    if (seal['protocol_sha256'] != ph or sha(base.with_suffix('.json')) != seal['packs'][fold]
            or sha(root / 'MDV2_COMPARISON.json') != seal['comparison_sha256']
            or metadata['comparison_sha256'] != seal['comparison_sha256']
            or metadata['identity'] != p['identities'][fold] or metadata['protocol_sha256'] != ph
            or metadata['fold'] != fold or sha(base.with_suffix('.npz')) != metadata['prediction_sha256']):
        raise ValueError('Pack identity/hash changed')
    with np.load(base.with_suffix('.npz'), allow_pickle=False) as z:
        arrays = {key: z[key] for key in z.files}
    if {k: ahash(v) for k, v in arrays.items()} != metadata['array_sha256']:
        raise ValueError('Pack array hash changed')
    data, names = read_data(repo)
    expected, receipts, comparison = _fold_arrays(repo, root, p, ph, fold, data, names)
    if (set(arrays) != set(expected) or any(not np.array_equal(arrays[k], v) for k, v in expected.items())
            or receipts != metadata['jobs'] or comparison != metadata['mdv2_time_comparison'] or not comparison['passed']):
        raise ValueError('Pack/job OOF alignment changed')
    checked_protocol(repo, root)
    return arrays, metadata


def run(repo, output=None, deadline=None):
    root = home(repo, output)
    checked_protocol(repo, root)
    scheduler = load_module('_v8_pipeline_scheduler', Path(repo) / SCHEDULER)
    kwargs = {} if deadline is None else dict(deadline=deadline)
    result = scheduler.execute_jobs(read(root / 'BATCH.json')['scheduler_jobs'], root / 'scheduler', **kwargs)
    checked_protocol(repo, root)
    return result


def main():
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[key] = '1'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('freeze', 'worker', 'run', 'assemble'))
    parser.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--output', type=Path)
    parser.add_argument('--teacher-root', type=Path)
    parser.add_argument('--job', type=Path)
    parser.add_argument('--deadline', help='Timezone-aware scheduler admission deadline')
    args = parser.parse_args()
    if args.action == 'worker':
        if args.job is None:
            parser.error('worker requires --job')
        result = worker(args.repo, args.job, output=args.output)
    elif args.action == 'freeze':
        result = freeze(args.repo, args.output, args.teacher_root)
    elif args.action == 'run':
        result = run(args.repo, args.output, args.deadline)
        result = {key: result[key] for key in ('status', 'run_dir', 'state')}
    else:
        result = assemble(args.repo, args.output)
    print(json.dumps(result, ensure_ascii=False))
    if args.action == 'run' and result['status'] != 'completed':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
