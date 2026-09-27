"""Resource-aware local research queue. LLM proposals arrive via chat heartbeat.

No API keys, hidden test labels, official submission, or automatic promotion.
"""
from __future__ import annotations
import os
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '1'
import argparse
import hashlib
import importlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
OLD = HERE.parent / 'massdream_rrsi_v2_20260926'
DATA = HERE.parent / 'v20y_final_20260926' / 'data'
RUN = HERE / 'runs' / 'night_01'
BASE_NODE = 'r02_1_6520a7e7ad0e'
FAMILIES = {'direct_attention', 'residual_attention', 'additive_neural', 'shape_additive', 'kernel_residual', 'crossfit_complementarity'}


def now():
    return datetime.now(timezone.utc).isoformat()


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def write(p, value):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    temporary = p.with_name(p.name + f'.{os.getpid()}.partial')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(temporary, p)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def source_hashes():
    paths = list(HERE.glob('*.py')) + list(OLD.glob('*.py'))
    paths += list(DATA.parent.glob('*.py'))
    # The historical component imported by the neural/structural teacher.
    teacher = HERE.parent / 'v16_pressure_cross_target_20260924'
    paths += list(teacher.glob('*.py'))
    return {str(p.relative_to(REPO)).replace('\\', '/'): sha(p) for p in paths}


def verify_sources(expected):
    for path, digest in expected.items():
        if sha(REPO / path) != digest:
            raise ValueError('Frozen source changed: ' + path)


def metrics(y, pred):
    import numpy as np
    assert y.shape == pred.shape and y.shape[1] == 2
    if not np.isfinite(pred).all() or (pred <= 0).any():
        raise ValueError('Nonfinite/nonpositive prediction; no silent clipping')
    w = np.abs(y - pred).sum(axis=0) / np.abs(y).sum(axis=0)
    return {'score': float(100 - 50 * w.sum()), 'wmape_iron': float(w[0]),
            'wmape_time': float(w[1]), 'n': len(y)}


def prepare(deadline='2026-09-27T08:00:00+08:00'):
    import numpy as np
    if (RUN / 'PROTOCOL.json').exists():
        return read(RUN / 'PROTOCOL.json')
    previous = OLD / 'runs/cpu_v2_01'
    old_protocol = read(previous / 'PROTOCOL.json')
    tasks = []
    for task in old_protocol['fold_tasks']:
        stage = previous if task['fold'].startswith('dev') else previous / 'confirmation'
        cache = stage / 'jobs' / BASE_NODE
        record = read(cache / 'result.json')
        contract = next(f for f in record['fold_contract'] if f['fold'] == task['fold'])
        assert contract['train'] == task['train'] and contract['valid'] == task['valid']
        p = cache / (task['fold'] + '.npz')
        assert sha(p) == record['prediction_hashes'][p.name]
        with np.load(p) as a:
            assert a['valid'].tolist() == task['valid']
            assert not set(task['train']) & set(task['valid'])
            dst = RUN / 'baseline' / p.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(dst, train=task['train'], valid=task['valid'], pred=a['pred'])
        tasks.append({'fold': task['fold'], 'path': str(dst), 'sha256': sha(dst),
                      'train': task['train'], 'valid': task['valid'],
                      'source_prediction': str(p), 'source_sha256': sha(p)})
    champion = read(REPO / 'CURRENT_BEST.json')
    assert champion['current_best']['version'] == 'MDV2_TimeResidual_322'
    protocol = {'created_at': now(), 'deadline': deadline, 'stop_new_jobs_before_minutes': 45,
                'baseline_version': 'MDV2_TimeResidual_322', 'baseline_official_score': 96.4825,
                'champion_pointer_sha256': sha(REPO / 'CURRENT_BEST.json'),
                'data_hashes': {p.name: sha(p) for p in DATA.glob('train_*.csv')},
                'fold_tasks': tasks, 'seed': 260927, 'max_job_seconds': 2700,
                'cpu_thread_reserve': 2, 'memory_reserve_gib': 2.5,
                'initial_worker_memory_gib': .8,
                'historical_validation_reuse': True,
                'confirmation_policy': 'historically used 689 rows; freeze finalists before this night confirmation; no claim pristine',
                'test_labels_used': False, 'test_features_used_in_research': False,
                'max_rounds': 12, 'max_candidates_per_round': 12,
                'llm_policy': 'Actual Codex heartbeat writes new proposals from completed feedback; daemon never fabricates LLM proposals.'}
    write(RUN / 'PROTOCOL.json', protocol)
    write(RUN / 'STATE.json', {'stage': 'prepared', 'created_at': now(), 'active': [], 'completed_jobs': 0})
    return protocol


def enqueue(proposal_path, phase='development'):
    protocol = read(RUN / 'PROTOCOL.json')
    if time.time() >= datetime.fromisoformat(protocol['deadline']).timestamp() - 2700:
        raise ValueError('No new jobs within 45 minutes of night deadline')
    proposal = read(proposal_path)
    round_id = int(proposal['round'])
    if not 0 <= round_id < protocol['max_rounds']:
        raise ValueError('Round cap exceeded')
    candidates = proposal['candidates']
    if not 1 <= len(candidates) <= protocol['max_candidates_per_round']:
        raise ValueError('Candidate count out of bounds')
    if phase not in ('development', 'confirmation'):
        raise ValueError('Invalid phase')
    hashes = source_hashes()
    version = fingerprint(hashes)[:16]
    snapshot = RUN / 'source_versions' / version
    for path, digest in hashes.items():
        dst = snapshot / path
        if dst.exists():
            assert sha(dst) == digest
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes((REPO / path).read_bytes())
    write(snapshot / 'HASHES.json', hashes)
    existing = list((RUN / 'queue').glob('*.json')) if (RUN / 'queue').exists() else []
    seen = {read(p)['identity'] for p in existing}
    selected, records = [], []
    batch_id = f'{phase}_r{round_id:02d}'
    if (RUN / 'batches' / (batch_id + '.json')).exists():
        raise FileExistsError('Batch already frozen')
    seeds = proposal.get('seeds', [protocol['seed']])
    if not 1 <= len(seeds) <= 3 or len(set(seeds)) != len(seeds):
        raise ValueError('Require 1..3 unique seeds')
    expanded = [dict(c, seed=s, replicate_of=c['id']) for c in candidates for s in c.get('seeds', seeds)]
    for c in expanded:
        recipe = c['recipe']
        if recipe.get('family') not in FAMILIES:
            raise ValueError('Unsupported family; implement and test before queuing')
        if not c.get('hypothesis') or not c.get('success_diagnostic'):
            raise ValueError('Research hypothesis and diagnostic required')
        if recipe['family'] in ('direct_attention', 'residual_attention', 'additive_neural'):
            from neural import validate_recipe
            recipe = validate_recipe(recipe)
        elif recipe['family'] == 'crossfit_complementarity':
            from complementarity import validate_recipe
            recipe = validate_recipe(recipe)
        else:
            from structural import _validate_recipe
            _validate_recipe(recipe)
        seed = int(c.get('seed', protocol['seed']))
        identity = fingerprint({'recipe': recipe, 'seed': seed, 'phase': phase,
                                'model_source': {k: v for k, v in hashes.items() if k.endswith(('neural.py', 'structural.py', 'complementarity.py'))}})
        if identity in seen:
            raise ValueError('Duplicate actual experiment: ' + c['id'])
        seen.add(identity)
        ident = f'{batch_id}_{identity[:12]}'
        record = dict(c, recipe=recipe, id=ident, proposal_id=c['id'], identity=identity,
                      batch=batch_id, phase=phase, round=round_id, seed=seed,
                      created_at=now(), status='queued', source_hashes=hashes, source_version=version)
        records.append(record)
        selected.append(ident)
    write(RUN / 'batches' / (batch_id + '.json'), {'batch': batch_id, 'phase': phase, 'round': round_id,
          'frozen_at': now(), 'proposal': str(Path(proposal_path).resolve()), 'proposal_sha256': sha(proposal_path),
          'source_version': version, 'jobs': selected, 'job_records': records, 'agent_proposal': proposal})
    for record in records:
        write(RUN / 'queue' / (record['id'] + '.json'), record)
    return {'batch': batch_id, 'jobs': selected, 'source_version': version}


def worker(job_path):
    import numpy as np
    import psutil
    from threadpoolctl import threadpool_limits
    sys.path.insert(0, str(DATA.parent))
    from core import read_train, ALL_FEATURES
    job = read(job_path)
    out = RUN / 'jobs' / job['id']
    out.mkdir(parents=True, exist_ok=True)
    result = dict(job, status='running', started_at=now(), pid=os.getpid(), folds=[])
    start = time.monotonic()
    try:
        protocol = read(RUN / 'PROTOCOL.json')
        verify_sources(job['source_hashes'])
        for path, digest in protocol['data_hashes'].items():
            assert sha(DATA / path) == digest
        assert sha(REPO / 'CURRENT_BEST.json') == protocol['champion_pointer_sha256']
        data = read_train(DATA)
        module = importlib.import_module('complementarity' if job['recipe']['family'] == 'crossfit_complementarity' else
            'structural' if job['recipe']['family'] in ('shape_additive', 'kernel_residual') else 'neural')
        ys, bs, ps, raws = [], [], [], []
        for fold in protocol['fold_tasks']:
            if (job['phase'] == 'development') != fold['fold'].startswith('dev'):
                continue
            verify_sources(job['source_hashes'])
            assert sha(fold['path']) == fold['sha256']
            with np.load(fold['path']) as base:
                train, valid, baseline = base['train'], base['valid'], base['pred']
            x = data[ALL_FEATURES].to_numpy(float)
            y = data[['tap_iron', 'tap_time_len']].to_numpy(float)
            with threadpool_limits(limits=1):
                raw, meta = module.fit_predict(job['recipe'], x[train], y[train], x[valid],
                                              seed=job['seed'], feature_names=ALL_FEATURES)
            raw = np.asarray(raw, dtype=float)
            pred = raw.copy()
            scope = job['recipe'].get('target_scope', 'both')
            if scope == 'time':
                pred[:, 0] = baseline[:, 0]
            elif scope == 'iron':
                pred[:, 1] = baseline[:, 1]
            elif scope != 'both':
                raise ValueError('Unknown scope')
            # Training diagnostics are model returns; heldout labels were not passed to fit_predict.
            arrays = {'train': train, 'valid': valid, 'pred': pred, 'raw': raw}
            train_pred = meta.pop('train_predictions', None)
            teacher = meta.pop('teacher_eval_predictions', None)
            for key in list(meta):
                if isinstance(meta[key], np.ndarray):
                    arrays['diagnostic_' + key] = meta.pop(key)
            train_score = metrics(y[train], np.asarray(train_pred)) if train_pred is not None else None
            if train_pred is not None:
                arrays['train_pred'] = np.asarray(train_pred)
            if teacher is not None:
                arrays['teacher_pred'] = np.asarray(teacher)
            np.savez_compressed(out / (fold['fold'] + '.npz'), **arrays)
            cm, bm, rm = metrics(y[valid], pred), metrics(y[valid], baseline), metrics(y[valid], raw)
            score_keys = ['wmape_iron', 'wmape_time'] if scope == 'both' else ['wmape_' + scope]
            scoped_gap = None if train_score is None else 100 * float(np.mean([rm[k]-train_score[k] for k in score_keys]))
            detail = {'fold': fold['fold'], 'candidate': cm, 'baseline': bm, 'raw': rm,
                      'delta_score': cm['score'] - bm['score'], 'training': train_score,
                      'train_raw_validation_gap': None if train_score is None else train_score['score'] - rm['score'],
                      'active_target_generalization_gap': scoped_gap,
                      'teacher_only': None if teacher is None else metrics(y[valid], np.asarray(teacher)),
                      'learner': meta, 'prediction_sha256': sha(out / (fold['fold'] + '.npz'))}
            result['folds'].append(detail)
            write(out / 'progress.json', result)
            ys.append(y[valid]); bs.append(baseline); ps.append(pred); raws.append(raw)
            verify_sources(job['source_hashes'])
        ya, ba, pa, ra = map(np.concatenate, (ys, bs, ps, raws))
        bm, cm, rm = metrics(ya, ba), metrics(ya, pa), metrics(ya, ra)
        gaps = [f['active_target_generalization_gap'] for f in result['folds'] if f['active_target_generalization_gap'] is not None]
        result.update(status='completed', metrics=cm, baseline_metrics=bm, raw_metrics=rm,
                      outcome={'delta_score': cm['score']-bm['score'],
                               'delta_iron': 50*(bm['wmape_iron']-cm['wmape_iron']),
                               'delta_time': 50*(bm['wmape_time']-cm['wmape_time'])},
                      mean_generalization_gap=float(np.mean(gaps)) if gaps else None)
        result['critic'] = {'large_generalization_gap': any(g > 2.0 for g in gaps),
                            'all_folds_lose': all(f['delta_score'] < 0 for f in result['folds']),
                            'outer_labels_used_for_training_or_stopping': False,
                            'requires_diagnosis_not_automatic_family_veto': True}
    except Exception:
        result.update(status='failed', error=traceback.format_exc())
    memory = psutil.Process().memory_info()
    result.update(completed_at=now(), seconds=time.monotonic()-start,
                  peak_rss_bytes=getattr(memory, 'peak_wset', memory.rss),
                  official_score=None)
    write(out / 'result.json', result)
    return {'id': job['id'], 'status': result['status'], 'outcome': result.get('outcome'),
            'seconds': result['seconds']}


def events(message):
    p = RUN / 'EVENTS.jsonl'
    with p.open('a', encoding='utf-8') as f:
        f.write(json.dumps(dict(time=now(), **message), ensure_ascii=False) + '\n')


def snapshot():
    state = read(RUN / 'STATE.json') if (RUN / 'STATE.json').exists() else {}
    results = [read(p) for p in (RUN / 'jobs').glob('*/result.json')] if (RUN / 'jobs').exists() else []
    batches = []
    for p in sorted((RUN / 'batches').glob('*.json')):
        b = read(p); done = [r for r in results if r['id'] in b['jobs']]
        batches.append({'batch': b['batch'], 'total': len(b['jobs']), 'finished': len(done),
                        'needs_agent_feedback': len(done)==len(b['jobs']) and not (RUN/'reviews'/(b['batch']+'.json')).exists()})
    return {'state': state, 'batches': batches,
            'total_results':len(results),
            'recent_results': [{k:r.get(k) for k in ('id','batch','status','outcome','mean_generalization_gap','critic','seconds')}
                        for r in sorted(results,key=lambda r:r.get('completed_at',''))[-8:]]}


def resource_limit(protocol, active, historical_peaks=()):
    import psutil
    gib = 2**30
    memory = psutil.virtual_memory()
    estimate = max(.75*gib, max(historical_peaks, default=protocol['initial_worker_memory_gib']*gib)*1.25)
    cpu_limit = max(1, (psutil.cpu_count() or 2)-protocol['cpu_thread_reserve'])
    free_slots = max(0, int((memory.available-protocol['memory_reserve_gib']*gib)//estimate))
    return min(cpu_limit, len(active)+free_slots), {'available_gib':memory.available/gib,
             'estimated_worker_gib':estimate/gib, 'cpu_cap':cpu_limit,
             'memory_reserve_gib':protocol['memory_reserve_gib']}


def serve(poll=10):
    import psutil
    protocol = read(RUN / 'PROTOCOL.json')
    deadline = datetime.fromisoformat(protocol['deadline']).timestamp()
    exclusive = (RUN / 'daemon.lock').open('a+b')
    exclusive.seek(0, 2)
    if exclusive.tell() == 0:
        exclusive.write(b'0'); exclusive.flush()
    exclusive.seek(0)
    if os.name == 'nt':
        import msvcrt
        try:msvcrt.locking(exclusive.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            exclusive.close()
            raise RuntimeError('Another daemon holds the exclusive lock')
    else:
        import fcntl
        fcntl.flock(exclusive.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    lock = RUN / 'DAEMON.json'
    if lock.exists():
        previous = read(lock)
        try:
            process = psutil.Process(previous['pid'])
            if abs(process.create_time()-previous['process_created']) < .1:
                raise RuntimeError('Existing daemon alive')
        except psutil.NoSuchProcess:
            pass
    write(lock, {'pid':os.getpid(), 'process_created':psutil.Process().create_time(), 'started_at':now()})
    # Scope wakefulness to this process lifetime; do not change the Windows power plan.
    awake = None
    if os.name == 'nt':
        import ctypes
        awake = ctypes.windll.kernel32.SetThreadExecutionState
        awake(0x80000001)
    active, peaks, emitted_batches = {}, [], set()
    # Existing orphan workers must finish before any new launch on daemon restart.
    for p in (RUN/'active').glob('*.json'):
        orphan=read(p)
        try:
            process=psutil.Process(orphan['pid'])
            if orphan.get('process_created') is not None and abs(process.create_time()-orphan['process_created']) < .1:
                active[orphan['id']]={'proc':process,'orphan':True,'started':orphan['started_epoch'],'log':None}
        except psutil.NoSuchProcess:
            pass
    events({'event':'daemon_started','pid':os.getpid()})
    try:
        while True:
            for ident,item in list(active.items()):
                proc=item['proc']
                finished=(not proc.is_running()) if item.get('orphan') else proc.poll() is not None
                over_budget=time.time()-item['started'] > protocol['max_job_seconds']
                if over_budget or time.time() >= deadline:
                    if not finished:
                        proc.terminate()
                        try:proc.wait(timeout=10)
                        except Exception:proc.kill()
                        finished=True
                if finished:
                    if item['log']:item['log'].close()
                    result_path=RUN/'jobs'/ident/'result.json'
                    if not result_path.exists():
                        job=read(RUN/'queue'/(ident+'.json'))
                        write(result_path,dict(job,status='incomplete_deadline' if time.time()>=deadline else 'failed',
                              error='Worker ended without complete result (timeout or exception); partial folds preserved.',completed_at=now()))
                    r=read(result_path)
                    if r.get('peak_rss_bytes'):peaks.append(r['peak_rss_bytes'])
                    events({'event':'job_completed','id':ident,'status':r['status'],'outcome':r.get('outcome')})
                    del active[ident]
            cap,resources=resource_limit(protocol,active,peaks)
            queued=[]
            published={i for bp in (RUN/'batches').glob('*.json') for i in read(bp)['jobs']}
            for p in sorted((RUN/'queue').glob('*.json')):
                ident=p.stem
                if ident in published and ident not in active and not (RUN/'jobs'/ident/'result.json').exists():queued.append(p)
            stopping=(RUN/'STOP').exists() or time.time()>=deadline
            allow_launch=not stopping and time.time()<deadline-protocol['stop_new_jobs_before_minutes']*60
            while allow_launch and queued and len(active)<cap:
                p=queued.pop(0);ident=p.stem
                out=RUN/'jobs'/ident;out.mkdir(parents=True,exist_ok=True)
                log=(out/'worker.log').open('ab')
                proc=subprocess.Popen([sys.executable,str(HERE/'runner.py'),'worker','--job',str(p)],
                    cwd=str(HERE),stdout=log,stderr=subprocess.STDOUT,
                    creationflags=(subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS) if os.name=='nt' else 0)
                active[ident]={'proc':proc,'started':time.time(),'log':log}
                try:created = psutil.Process(proc.pid).create_time()
                except psutil.NoSuchProcess:created = None
                write(RUN/'active'/(ident+'.json'),{'id':ident,'pid':proc.pid,'process_created':created,
                                                       'started_epoch':active[ident]['started']})
                events({'event':'job_started','id':ident,'pid':proc.pid})
            results=[read(p) for p in (RUN/'jobs').glob('*/result.json')]
            done={r['id'] for r in results}
            for p in sorted((RUN/'batches').glob('*.json')):
                b=read(p)
                if set(b['jobs'])<=done and b['batch'] not in emitted_batches:
                    events({'event':'batch_completed','batch':b['batch'],'requires_agent_feedback':True})
                    emitted_batches.add(b['batch'])
                    digest=build_feedback(b['batch'])
                    write(RUN/'feedback'/(b['batch']+'.json'),digest)
            stage='stopped' if stopping and not active else ('training' if active else 'waiting_for_agent' if not queued else 'waiting_for_resources_or_launch_cutoff')
            write(RUN/'STATE.json',{'updated_at':now(),'stage':stage,'pid':os.getpid(),'deadline':protocol['deadline'],
                                   'active':[{'id':i,'pid':v['proc'].pid} for i,v in active.items()],
                                   'queued':len(queued),'worker_capacity':cap,'resources':resources,
                                   'completed_jobs':sum(r['status']=='completed' for r in results),
                                   'failed_jobs':sum(r['status']!='completed' for r in results)})
            if stopping and not active:break
            time.sleep(poll)
    finally:
        if awake:awake(0x80000000)
        exclusive.close()
        events({'event':'daemon_stopped','pid':os.getpid()})


def build_feedback(batch):
    b=read(RUN/'batches'/(batch+'.json'))
    results=[read(RUN/'jobs'/i/'result.json') for i in b['jobs']]
    all_results={p.parent.name:read(p) for p in (RUN/'jobs').glob('*/result.json')}
    digest=[]
    for r in results:
        parent=all_results.get(r.get('parent_id'))
        comparable=bool(parent and parent.get('status')=='completed' and parent.get('phase')==r.get('phase') and parent.get('seed')==r.get('seed'))
        improvement=None
        if r.get('status')=='completed' and comparable:
            improvement={k:r['outcome'][k]-parent['outcome'][k] for k in r['outcome']}
        digest.append({k:r.get(k) for k in ('id','hypothesis','recipe','status','outcome','raw_metrics','baseline_metrics','mean_generalization_gap','critic','seconds','error')} |
                      {'parent_id':r.get('parent_id'),'parent_progress':improvement,
                       'training_diagnostics':[{'fold':f['fold'],'training':f['training'],'raw':f['raw'],'teacher_only':f['teacher_only'],
                         'inner_best_epoch':f['learner'].get('inner',{}).get('best_epochs'),
                         'actual_epochs':f['learner'].get('actual_epochs'),
                         'neural_noop':f['learner'].get('actual_epochs') == 0,
                         'active_target_generalization_gap':f.get('active_target_generalization_gap'),
                         'train_prediction_semantics':f['learner'].get('train_prediction_teacher',f['learner'].get('train_prediction_semantics'))} for f in r.get('folds',[])]})
    values=[r['outcome']['delta_score'] for r in results if r.get('status')=='completed']
    # Keep negative exploration progress visible. Incumbent gain is a distinct statistic.
    return {'batch':batch,'created_at':now(),'complete':True,'records':digest,
            'best_candidate_delta':max(values) if values else None,
            'incumbent_gain':max([0.0]+values),'untried_proposal_reward':None,
            'requires_actual_llm_next_proposal':True,
            'next_research_questions':['Which changed representation or relation helped?',
               'Was loss caused by teacher mismatch, fitting failure, or train-validation divergence?',
               'Does a negative branch improve vs its own parent?',
               'Keep Attention exploration, but change a specific causal hypothesis, not only train longer.']}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('command',choices=['prepare','enqueue','serve','worker','snapshot','stop'])
    parser.add_argument('--proposal',type=Path);parser.add_argument('--job',type=Path)
    parser.add_argument('--phase',default='development');parser.add_argument('--deadline',default='2026-09-27T08:00:00+08:00')
    args=parser.parse_args()
    if args.command=='prepare':result=prepare(args.deadline);result={k:v for k,v in result.items() if k!='fold_tasks'}
    elif args.command=='enqueue':result=enqueue(args.proposal,args.phase)
    elif args.command=='worker':result=worker(args.job)
    elif args.command=='serve':return serve()
    elif args.command=='snapshot':result=snapshot()
    else:(RUN/'STOP').touch();result={'stop_requested':True}
    print(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))


if __name__=='__main__':main()
