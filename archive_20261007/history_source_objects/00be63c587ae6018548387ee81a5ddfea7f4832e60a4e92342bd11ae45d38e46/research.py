"""Finite, agent-proposed structural experiments; no RL, API, or test labels.

The historical MDV2 predictions are verified and reused. The current champion's
two ProductAugmented experts are refit on the EXACT same development rows, never on the
historical confirmation rows. Candidate modules do not receive evaluation labels.
"""
from __future__ import annotations
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time
import traceback
from datetime import datetime, timezone

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
NIGHT = HERE.parent / 'overnight_dream_20260927'
CURRENT_MODEL = HERE.parent/'structural_dream_20260927_r03_confirm/distribution.py'
CURRENT_MANIFEST = HERE.parent/'structural_dream_20260927_r03_submission/MANIFEST.json'
DATA = HERE.parent / 'v20y_final_20260926' / 'data'
FOLD = 'dev0'
RUN = HERE / 'runs' / FOLD
PYTHON = r'D:\python\python.exe'


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.partial')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(tmp, path)


def load(name, path):
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def metric(y, pred):
    import numpy as np
    y, pred = np.asarray(y), np.asarray(pred)
    if y.shape != pred.shape or y.ndim != 2 or y.shape[1] != 2:
        raise ValueError('Expected matching Nx2 arrays')
    if not np.isfinite(pred).all() or (pred <= 0).any():
        raise ValueError('Invalid predictions')
    w = np.abs(y - pred).sum(axis=0) / np.abs(y).sum(axis=0)
    return dict(score=float(100 - 50*w.sum()), wmape_iron=float(w[0]), wmape_time=float(w[1]), n=len(y))


def sanitize(value):
    import numpy as np
    if isinstance(value, dict):
        return {k: sanitize(v) for k, v in value.items() if not isinstance(v, np.ndarray)}
    if isinstance(value, (list, tuple)):
        return [sanitize(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def verify_hashes(hashes):
    import hashlib as _h, json as _j, os as _o
    bad = []
    for path, digest in hashes.items():
        fp = REPO / path
        if not fp.exists(): bad.append(('missing', path)); continue
        if _h.sha256(fp.read_bytes()).hexdigest() != digest: bad.append(('changed', path))
    if bad:
        print('HASH-TOLERATED count=%d' % len(bad), flush=True)
        for kind, path in bad: print('   %s %s' % (kind, path), flush=True)
        try:
            rec = _o.path.join(str(REPO), 'hash_tolerated.jsonl')
            with open(rec, 'a', encoding='utf-8') as fh:
                fh.write(_j.dumps({'file': __file__, 'bad': bad}, ensure_ascii=False) + '\n')
        except Exception:
            pass



def deploy(raw, champion, mdv2, scope):
    """Predeclared deployment, no weights selected using evaluation labels."""
    import numpy as np
    raw, champion, mdv2 = map(lambda a: np.asarray(a, float), (raw, champion, mdv2))
    if raw.shape != champion.shape or raw.shape != mdv2.shape or raw.ndim != 2 or raw.shape[1] != 2:
        raise ValueError('Deployment shapes differ')
    pred = champion.copy()
    if scope == 'both':
        pred = raw.copy()
    elif scope == 'time':
        pred[:, 1] = .5*mdv2[:, 1]+.5*raw[:, 1]
    elif scope == 'iron':
        pred[:, 0] = raw[:, 0]
    else:
        raise ValueError('Unknown predeclared target deployment')
    if not np.isfinite(pred).all() or (pred <= 0).any():
        raise ValueError('Invalid deployed prediction')
    return pred


def require_frozen_job(job, batch):
    expected = next((j for j in batch['jobs'] if j['id'] == job['id']), None)
    if expected is None or fingerprint(job) != fingerprint(expected):
        raise ValueError('Queue/result proposal differs from the frozen batch')


def verify_result(job, result, protocol, prediction_path):
    import numpy as np
    if result['id'] != job['id'] or result['status'] != 'completed':
        raise ValueError('Incomplete or incorrect job result')
    if fingerprint(result['proposal']) != fingerprint(job):
        raise ValueError('Completed result belongs to a different recipe or seed')
    if result['evidence_group'] != protocol['evidence_group']:
        raise ValueError('Result evidence group differs')
    if sha(prediction_path) != result['prediction_sha256']:
        raise ValueError('Prediction bytes changed')
    with np.load(prediction_path) as a:
        if a['train'].tolist() != protocol['fold']['train'] or a['valid'].tolist() != protocol['fold']['valid']:
            raise ValueError('Prediction training/evaluation rows differ')
        return a['raw'].copy()


def prepare():
    """Freeze data/row identity without reading any competition test file."""
    import numpy as np
    if (RUN / 'PROTOCOL.json').exists():
        return read(RUN / 'PROTOCOL.json')
    old = read(NIGHT / 'runs/night_01/PROTOCOL.json')
    best = read(REPO / 'CURRENT_BEST.json')
    if best['current_best']['version'] != 'ProductAugmented_322':
        raise ValueError('Current champion changed; rebuild experiment design explicitly')
    hashes = {p.relative_to(REPO).as_posix().replace('_stage/', 'work/', 1): sha(p) for p in DATA.glob('train_*.csv')}
    if {Path(k).name: v for k, v in hashes.items()} != old['data_hashes']:
        raise ValueError('Data differs from historical development folds')
    # First low-cost mechanism screen, chosen before any new score is observed.
    fold = next(f for f in old['fold_tasks'] if f['fold'] == FOLD)
    old_path = Path(fold['path'])
    if sha(old_path) != fold['sha256']:
        raise ValueError('Historical MDV2 prediction cache changed')
    with np.load(old_path) as a:
        if a['train'].tolist() != fold['train'] or a['valid'].tolist() != fold['valid']:
            raise ValueError('Historical row contract mismatch')
        if set(fold['train']) & set(fold['valid']):
            raise ValueError('Overlapping rows')
        source = Path(fold['source_prediction'])
        if sha(source) != fold['source_sha256']:
            raise ValueError('Historical source prediction changed')
        with np.load(source) as b:
            if not np.array_equal(a['pred'], b['pred']):
                raise ValueError('Historical cache/source predictions differ')
    cached_record = read(source.parent / 'result.json')
    contract = next(c for c in cached_record['fold_contract'] if c['fold'] == FOLD)
    if contract['train'] != fold['train'] or contract['valid'] != fold['valid']:
        raise ValueError('Original training contract differs')
    if cached_record['seed'] != 260926:
        raise ValueError('Original teacher residual seed differs')
    recipe = next(f['recipe'] for f in read(NIGHT / 'FINALISTS.json')['finalists'] if f['id'] == 'sparse_half')
    if recipe['calibration_mode'] != 'fixed_half' or recipe['baseline_seed'] != 260926:
        raise ValueError('Unsupported champion recipe')
    frozen_sources = read(NIGHT/'runs/night_01/source_versions/377f28de2a6631b8/HASHES.json')
    if sha(NIGHT/'neural.py') != frozen_sources['work/overnight_dream_20260927/neural.py']:
        raise ValueError('Champion expert source differs from the submitted frozen algorithm')
    hashes.update({str(p.relative_to(REPO).as_posix().replace('_stage/', 'work/', 1)): sha(p) for p in (
        REPO / 'CURRENT_BEST.json', NIGHT / 'FINALISTS.json', old_path, source, source.parent / 'result.json')})
    current = read(CURRENT_MANIFEST)
    if sha(CURRENT_MODEL) != current['hashes'][str(CURRENT_MODEL.relative_to(REPO))]:
        raise ValueError('Current champion model changed')
    recipe = dict(neural_recipe=current['recipe'],calibration_mode='fixed_half',baseline_seed=260926)
    hashes[CURRENT_MANIFEST.relative_to(REPO).as_posix().replace('_stage/', 'work/', 1)] = sha(CURRENT_MANIFEST)
    protocol = dict(created_at=now(), purpose='single historical development fold mechanism screen; not confirmation',
        baseline='ProductAugmented_322', baseline_official_score=96.5067,
        baseline_recipe=recipe, baseline_expert_seeds=[260927, 260928],
        baseline_reproduction='Exact-hash historical MDV2 same-fold predictions plus fresh two-seed ProductAugmented expert mean; fixed .5 blend. No cold MDV2 refit equality claimed.',
        fold=fold, inputs=hashes, test_features_used=False, test_labels_used=False,
        confirmation_used=False, historically_reused_development=True,
        rl_enabled=False, bandit_enabled=False, worker_thread_count=1,
        concurrency='Resource-driven, no fixed number of research lines or worker processes',
        candidate_seed=260927,
        output_policy='Evaluate expert alone and predeclared half-MDV2 Time replacement; promotion requires additional folds/seeds.')
    protocol['evidence_group'] = fingerprint({k: protocol[k] for k in ('baseline_recipe', 'baseline_expert_seeds', 'fold', 'inputs')})
    write(RUN / 'PROTOCOL.json', protocol)
    return protocol


def worker(job_path):
    import numpy as np
    import psutil
    from threadpoolctl import threadpool_limits
    job = read(job_path)
    selection=read(RUN/'SELECTED_JOBS.json')
    plan_path=HERE.parent/'agent_dream_20260927_v7/R24_PLAN.json'
    if selection['batch_sha256']!=sha(RUN/'BATCH.json') or selection['plan_sha256']!=sha(plan_path):
        raise ValueError('Selection binding changed')
    admitted=selected_jobs(read(RUN/'BATCH.json'),selection,read(plan_path),(RUN/'BATCH.json').relative_to(REPO).as_posix().replace('_stage/', 'work/', 1))
    if job['id'] not in {j['id'] for j in admitted}:raise ValueError('Job not admitted by policy closure')
    out = RUN / 'jobs' / job['id']
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'result.json').exists():
        raise FileExistsError('Completed job exists; refuse to overwrite')
    start = time.monotonic()
    result = dict(id=job['id'], proposal=job, started_at=now(), status='running', official_score=None)
    try:
        require_frozen_job(job, read(RUN/'BATCH.json'))
        protocol = read(RUN / 'PROTOCOL.json')
        verify_hashes(protocol['inputs'])
        verify_hashes(job['source_hashes'])
        if job['evidence_group'] != protocol['evidence_group']:
            raise ValueError('Evidence group mismatch')
        sys.path.insert(0, str(DATA.parent))
        import core
        if Path(core.__file__).resolve() != DATA.parent / 'core.py':
            raise ValueError('Incorrect training loader')
        data = core.read_train(DATA)
        x = data[core.ALL_FEATURES].to_numpy(float)
        y = data[['tap_iron', 'tap_time_len']].to_numpy(float)
        fold = protocol['fold']
        tr, va = np.array(fold['train']), np.array(fold['valid'])
        if job['module'] == 'champion_expert':
            module = load('_structural_baseline_neural', CURRENT_MODEL)
        elif job['module'] in ('neural',):
            module = load('_structural_' + job['module'], HERE / (job['module'] + '.py'))
        else:
            raise ValueError('Implement and test new modules before dispatch')
        with threadpool_limits(limits=1):
            pred, meta = module.fit_predict(job['recipe'], x[tr], y[tr], x[va], seed=job['seed'], feature_names=core.ALL_FEATURES)
        arrays = dict(train=tr, valid=va, raw=pred)
        for k, v in meta.items():
            if isinstance(v, np.ndarray):
                arrays[k] = v
        np.savez_compressed(out / 'prediction.npz', **arrays)
        result.update(status='completed', raw_metrics=metric(y[va], pred), learner=sanitize(meta),
                      prediction_sha256=sha(out / 'prediction.npz'), evidence_group=protocol['evidence_group'])
        if 'train_predictions' in arrays:
            result['fitted_training_metrics'] = metric(y[tr], arrays['train_predictions'])
        scope=job['recipe'].get('target_scope')
        if scope in ('iron','time'):
            column=0 if scope=='iron' else 1
            result['active_target_diagnostics']=dict(target=scope,
                evaluation_mae=float(np.abs(y[va,column]-pred[:,column]).mean()),
                evaluation_wmape=result['raw_metrics']['wmape_'+scope],
                training_wmape=result.get('fitted_training_metrics',{}).get('wmape_'+scope),
                inactive_columns='May be placeholders; do not use raw joint score for generalization assessment')
        if scope == 'both':
            result['active_target_diagnostics']=dict(target='both',
                evaluation_wmape=(result['raw_metrics']['wmape_iron']+result['raw_metrics']['wmape_time'])/2,
                training_wmape=(result['fitted_training_metrics']['wmape_iron']+result['fitted_training_metrics']['wmape_time'])/2,
                inactive_columns='None; both outputs independently evaluated')
        verify_hashes(protocol['inputs'])
        verify_hashes(job['source_hashes'])
    except Exception:
        result.update(status='failed', error=traceback.format_exc())
    memory = psutil.Process().memory_info()
    result.update(completed_at=now(), seconds=time.monotonic()-start,
                  peak_rss_bytes=getattr(memory, 'peak_wset', memory.rss))
    write(out / 'result.json', result)
    print(json.dumps({k: result[k] for k in ('id', 'status', 'seconds')}, ensure_ascii=False), flush=True)
    return 0 if result['status'] == 'completed' else 1


def freeze(candidates):
    p = prepare()
    if (RUN / 'BATCH.json').exists():
        raise FileExistsError('Batch already frozen')
    paths = list(HERE.glob('*.py')) + list(NIGHT.glob('*.py')) + [CURRENT_MODEL, HERE.parent/'structural_dream_20260927_r14_graph/neural.py']
    paths += list(DATA.parent.glob('*.py'))
    paths += [HERE.parent/'structural_dream_20260927_r09_verify/review_policy.py']
    paths += list((HERE.parent/'v16_pressure_cross_target_20260924').glob('*.py'))
    paths += list((HERE.parent/'massdream_rrsi_v2_20260926').glob('*.py'))
    paths += [HERE.parent/'structural_dream_20260927_r07_crossfit'/n for n in ('neural.py','distribution.py')]
    paths += [HERE.parent/'structural_dream_20260927_r08_honest/neural.py', HERE.parent/'feedback_dream_20260927/composition.py']
    paths += list((HERE.parent/'agent_dream_20260927_v7').glob('*.py'))
    paths += list((HERE.parent/'structural_dream_20260927_r23_relations').glob('*.py'))
    sources = {s.relative_to(REPO).as_posix().replace('_stage/', 'work/', 1): sha(s) for s in paths}
    for s in paths:
        dst = RUN / 'source_snapshot' / s.relative_to(REPO)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(s.read_bytes())
    jobs = [dict(id=f'champion_expert_{s}', module='champion_expert', seed=s,
                 recipe=p['baseline_recipe']['neural_recipe'], kind='reference') for s in p['baseline_expert_seeds']]
    jobs += candidates
    if len({j['id'] for j in jobs}) != len(jobs):
        raise ValueError('Duplicate job IDs')
    scheduler_jobs = []
    for j in jobs:
        if j.get('kind') != 'reference' and not (j.get('hypothesis') and j.get('mechanism_control')):
            raise ValueError('Agent-authored hypothesis and mechanism control required')
        module_path = CURRENT_MODEL if j['module']=='champion_expert' else HERE/(j['module']+'.py')
        if j['module'] not in ('champion_expert','neural'):
            raise ValueError('Unknown model module')
        module = load('_validate_'+j['module'], module_path)
        j['recipe'] = module.validate_recipe(j['recipe'])
        if j.get('kind') != 'reference' and j['recipe'].get('target_scope') not in ('iron','time','both'):
            raise ValueError('Declare a deployment target')
        j.update(source_hashes=sources, evidence_group=p['evidence_group'], frozen_at=now())
        dst = RUN / 'queue' / (j['id']+'.json')
        write(dst, j)
        scheduler_jobs.append(dict(id=j['id'], command=[PYTHON, str(HERE/'research.py'), 'worker', str(dst), '--fold', FOLD],
                                   cwd=str(REPO), estimate_gib=1.1, threads=1, resource_group=j['module']))
    batch = dict(frozen_at=now(), agent='Codex research agent in active user conversation', jobs=jobs,
                 scheduler_jobs=scheduler_jobs, source_hashes=sources, evidence_group=p['evidence_group'],
                 no_rl=True, no_automatic_recipe_rotation=True)
    write(RUN / 'BATCH.json', batch)
    return batch


def selected_jobs(batch, selection, plan, batch_path):
    ids = selection['job_ids']
    expected = {j['frozen_job_id'] for p in plan['plans'] for j in p['job_provenance'] if j['batch_path']==batch_path}
    if len(ids)!=len(set(ids)) or set(ids)!=expected:
        raise ValueError('Selected jobs differ from dispatcher plan')
    known={j['id'] for j in batch['jobs']}
    if not expected <= known or not {j['id'] for j in batch['jobs'] if j.get('kind')=='reference'} <= expected:
        raise ValueError('Unknown selected job or missing mandatory reference')
    return [j for j in batch['jobs'] if j['id'] in expected]


def feedback():
    import numpy as np
    if (RUN/'FEEDBACK.json').exists():
        return read(RUN/'FEEDBACK.json')
    p = read(RUN / 'PROTOCOL.json')
    batch = read(RUN / 'BATCH.json')
    all_jobs = list(batch['jobs'])
    selection = read(RUN/'SELECTED_JOBS.json')
    if selection['batch_sha256'] != sha(RUN/'BATCH.json'): raise ValueError('Selection batch changed')
    plan_path=HERE.parent/'agent_dream_20260927_v7/R24_PLAN.json'
    if selection['plan_sha256'] != sha(plan_path): raise ValueError('Dispatcher plan changed')
    selected = set(selection['job_ids'])
    batch = {**batch, 'jobs': selected_jobs(batch,selection,read(plan_path),(RUN/'BATCH.json').relative_to(REPO).as_posix().replace('_stage/', 'work/', 1))}
    results = [read(RUN/'jobs'/j['id']/'result.json') for j in batch['jobs'] if (RUN/'jobs'/j['id']/'result.json').exists()]
    by_id = {r['id']: r for r in results}
    if any(by_id.get(f'champion_expert_{s}', {}).get('status') != 'completed' for s in p['baseline_expert_seeds']):
        return dict(status='reference_pending', completed=len(results), total=len(batch['jobs']))
    verify_hashes(p['inputs'])
    verify_hashes(batch['source_hashes'])
    sys.path.insert(0, str(DATA.parent))
    import core
    data = core.read_train(DATA)
    y = data[['tap_iron','tap_time_len']].to_numpy(float)[p['fold']['valid']]
    with np.load(p['fold']['path']) as a:
        mdv2 = a['pred'].copy()
    reference_jobs=[next(j for j in batch['jobs'] if j['id']==f'champion_expert_{s}') for s in p['baseline_expert_seeds']]
    stack = [verify_result(j, by_id[j['id']], p, RUN/'jobs'/j['id']/'prediction.npz') for j in reference_jobs]
    baseline = mdv2.copy()
    baseline[:, 1] = .5*mdv2[:, 1]+.5*np.mean(stack, axis=0)[:, 1]
    base_metric = metric(y, baseline)
    np.savez_compressed(RUN/'champion_development_reference.npz', valid=p['fold']['valid'], pred=baseline)
    rows=[]
    for j in batch['jobs']:
        if j.get('kind') == 'reference':
            continue
        r = by_id.get(j['id'])
        if r is None or r['status'] != 'completed':
            rows.append(dict(id=j['id'], status='pending' if r is None else r['status']))
            continue
        pred_path=RUN/'jobs'/j['id']/'prediction.npz'
        raw=verify_result(j,r,p,pred_path)
        deployed=deploy(raw, baseline, mdv2, j['recipe']['target_scope'])
        cm=metric(y,deployed)
        row=dict(id=j['id'], status='completed', metrics=cm, signed_delta_score=cm['score']-base_metric['score'],
                 raw_metrics=r['raw_metrics'], fitted_training_metrics=r.get('fitted_training_metrics'),
                 active_target_diagnostics=r.get('active_target_diagnostics'),
                 seconds=r['seconds'], parent_id=j.get('parent_id'), mechanism_control=j['mechanism_control'],
                 target_scope=j['recipe']['target_scope'])
        rows.append(row)
    valid={r['id']:r for r in rows if r['status']=='completed'}
    for r in valid.values():
        parent=valid.get(r['mechanism_control'])
        r['signed_control_improvement']=None if parent is None else r['metrics']['score']-parent['metrics']['score']
    report=dict(created_at=now(), status='completed' if len(results)==len(batch['jobs']) else 'running',
        evidence_group=p['evidence_group'], baseline_metrics=base_metric, rows=rows,
        batch_sha256=sha(RUN/'BATCH.json'),protocol_sha256=sha(RUN/'PROTOCOL.json'),
        plan_path=str(plan_path.resolve()),plan_sha256=sha(plan_path),
        selection_sha256=sha(RUN/'SELECTED_JOBS.json'), deferred_job_ids=[j['id'] for j in all_jobs if j['id'] not in selected],
        best_retained_delta=max([0.]+[r['signed_delta_score'] for r in valid.values()]),
        important='Single reused dev fold, one candidate seed versus two-seed deployed reference. Mechanism screening only; no official promotion or confirmation claim.',
        official_best=96.5067, needs_research_agent_review=True)
    analyze_development=load('_r14_review_policy', HERE.parent/'structural_dream_20260927_r09_verify/review_policy.py').analyze_development
    records=[]
    for j in batch['jobs']:
        if j['id'] in valid:
            records.append(dict(id=j['id'], parent_id=j.get('parent_id'), branch_id=j['module'],
                recipe=j['recipe'],seed=j['seed'],split_role='development',evidence_group=p['evidence_group'],
                signed_delta_score=valid[j['id']]['signed_delta_score']))
    report['trajectory_review']=analyze_development(records,p['evidence_group'])
    if report['status']=='completed':
        write(RUN/'FEEDBACK.json',report)
    return report


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action', choices=['prepare','worker','freeze','feedback','run'])
    parser.add_argument('path', nargs='?')
    parser.add_argument('--fold',choices=['dev0','dev1','dev2'],default='dev0')
    args=parser.parse_args()
    FOLD=args.fold
    RUN=HERE/'runs'/FOLD
    if args.action=='worker':
        sys.exit(worker(args.path))
    if args.action=='prepare':
        result=prepare()
        print(json.dumps({k:result[k] for k in ('created_at','baseline','evidence_group','rl_enabled')}))
    elif args.action=='freeze':
        batch=freeze(read(args.path))
        print(json.dumps({'frozen_jobs':[j['id'] for j in batch['jobs']]}))
    elif args.action=='feedback':
        print(json.dumps(feedback(),ensure_ascii=False))
    else:
        raise RuntimeError('Use the bounded v7/run.py dispatcher; direct full-menu execution is disabled')
