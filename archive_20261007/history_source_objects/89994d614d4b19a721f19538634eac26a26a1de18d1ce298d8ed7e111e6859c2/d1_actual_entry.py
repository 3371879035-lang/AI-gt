"""One immutable D1 arm through original internal selection/refit ABI.

Only training-partition targets are decoded. Outer predictions and cold replay
use features only; this engineering entry never evaluates outer scores.
"""
import os, sys
sys.dont_write_bytecode = True
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
import argparse, ctypes, datetime, hashlib, importlib.util, json, pathlib, subprocess, threading, time, traceback

ROOT = pathlib.Path(r'D:\AI+钢铁2\research\20261003_causal_reset')
STORE = ROOT / 'model_execution'

class Memory(ctypes.Structure):
    _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong)] + [(n, ctypes.c_ulonglong) for n in ('total', 'available', 'page', 'available_page', 'virtual', 'available_virtual', 'extended')]
def available_ram():
    m = Memory(); m.length = ctypes.sizeof(m)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)): raise OSError('RAM query')
    return m.available / 2**30

parser = argparse.ArgumentParser()
parser.add_argument('--source', required=True)
parser.add_argument('--arm', choices=('frozen_body', 'stopped_head_body', 'full_implicit_body'), required=True)
parser.add_argument('--cold', nargs=3, metavar=('MODEL', 'FEATURES', 'OUTPUT'))
args = parser.parse_args()
source = pathlib.Path(args.source).resolve()
if not (STORE / 'actual_snapshot').resolve() in source.parents: raise ValueError('source is not immutable owned snapshot')
if available_ram() < 5.9: raise RuntimeError('DEFERRED_RESOURCE_PRE_IMPORT')

def sha(p): return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(pathlib.Path(p).read_text('utf-8-sig'))
def save(path, value):
    path = pathlib.Path(path).resolve()
    if STORE.resolve() not in path.parents: raise ValueError('output outside owned store')
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.' + str(os.getpid()) + '.partial')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=True, allow_nan=False) + '\n', 'utf-8')
    os.replace(temp, path)

gate = read(STORE / 'D1_ACTUAL_WORKER_ROOT_REVIEW.json')
if gate['status'] != 'APPROVED_ACTUAL_FIXED_D1_DEV0_INTERNAL_ONLY': raise ValueError('root actual worker gate')
if str(source) != gate['snapshot_path']: raise ValueError('root snapshot mismatch')
for name, digest in gate['source_files'].items():
    if sha(source / name) != digest: raise ValueError('snapshot changed: ' + name)
if sha(__file__) != gate['source_files']['d1_actual_entry.py']: raise ValueError('entry changed')
if sha(ROOT / 'worker_template.py') != gate['worker_sha256']: raise ValueError('original learning ABI changed')
if sha(ROOT / 'data' / 'dataset.npz') != gate['dataset_sha256']: raise ValueError('official owned dataset changed')
if sha(ROOT / 'data' / 'parents_w07' / 'dev0' / 'predictions.npz') != gate['parent_prediction_sha256']: raise ValueError('partition changed')
if sha(ROOT / 'model_dream' / 'MODEL_D1_ACTUAL_FIXED_PROTOCOL.json') != gate['model_protocol_sha256']: raise ValueError('model protocol changed')

import numpy as np
import psutil
import torch
sys.path.insert(0, str(source))
import bilevel_service_model as sm
from actual_loader import p1_module
torch.set_num_threads(1)

folder = STORE / 'actual_d1' / args.arm
folder.mkdir(parents=True, exist_ok=True)

def compare(a, b):
    return dict(bitwise_equal=bool(np.array_equal(a, b)), max_abs_by_target=abs(a-b).max(0).tolist(), strict_1e_8=bool(np.allclose(a,b,rtol=0,atol=1e-8)))

def cold_check(model, features, expected, tag):
    model_path = folder / (tag + '.pt'); model.save(model_path)
    same = sm.Model.load(model_path).predict(features)
    xp = folder / (tag + '_X.npy'); np.save(xp, features)
    dest = folder / (tag + '_fresh.npy')
    proc = subprocess.run([sys.executable, '-X', 'utf8', '-B', str(source / 'd1_actual_entry.py'),
        '--source', str(source), '--arm', args.arm, '--cold', str(model_path), str(xp), str(dest)],
        cwd=source, capture_output=True, text=True, encoding='utf-8')
    save(folder / (tag + '_COLD_PROCESS.json'), dict(returncode=proc.returncode, stdout=proc.stdout, stderr=proc.stderr))
    if proc.returncode: raise RuntimeError('independent cold process failed: ' + proc.stderr)
    fresh = np.load(dest, allow_pickle=False)
    report = dict(model_path=str(model_path), model_sha256=sha(model_path), same_process=compare(expected, same),
        fresh_process=compare(expected, fresh), actual_targets_read=False)
    if not report['same_process']['bitwise_equal'] or not report['fresh_process']['bitwise_equal']: raise ValueError('cold serving changed')
    save(folder / (tag + '_COLD_REPORT.json'), report)
    return report

def run():
    if (folder / 'ACTUAL_REPORT.json').exists(): raise ValueError('completed arm already exists; no duplicate learning')
    tick = time.monotonic()
    me = psutil.Process(os.getpid())
    identity = dict(pid=me.pid, create_time=me.create_time(), exe=me.exe(), cmdline=me.cmdline(),
        source_path=str(source), arm=args.arm, phase='ACTUAL_D1_LABEL_LEARNING', threads_per_worker=1,
        source_review_sha256=sha(STORE / 'D1_ACTUAL_WORKER_ROOT_REVIEW.json'))
    save(folder / 'PROCESS.json', identity)
    phase = {'name':'load_bound_training_data'}
    finished = threading.Event()
    statistics = {'max_own_rss_gib':0., 'min_available_ram_gib':available_ram(), 'resource_violation':False}
    me.cpu_percent(None)
    def sample():
        while not finished.is_set():
            free = available_ram(); rss = me.memory_info().rss / 2**30
            statistics['max_own_rss_gib'] = max(statistics['max_own_rss_gib'], rss)
            statistics['min_available_ram_gib'] = min(statistics['min_available_ram_gib'], free)
            if free < 5: statistics['resource_violation'] = True
            save(folder / 'LIVE.json', dict(status='RUNNING', phase=phase['name'], elapsed_seconds=time.monotonic()-tick,
                own_cpu_one_core_percent=me.cpu_percent(None), own_rss_gib=rss, available_ram_gib=free,
                **statistics, process=identity, outer_targets_decoded=False, outer_scored=False))
            finished.wait(5)
    sampler = threading.Thread(target=sample, daemon=True); sampler.start()
    try:
        dataset = ROOT / 'data' / 'dataset.npz'
        with np.load(dataset, allow_pickle=False) as z:
            X = z['X'].astype(float); names = z['names'].tolist()
        with np.load(ROOT / 'data' / 'parents_w07' / 'dev0' / 'predictions.npz', allow_pickle=False) as z:
            indices = {k:z[k].astype(int) for k in ('selection_train_idx','selection_valid_idx','train_idx','valid_idx')}
        a,b,tr,va = [indices[k] for k in ('selection_train_idx','selection_valid_idx','train_idx','valid_idx')]
        if np.intersect1d(a,b).size or np.intersect1d(tr,va).size or not np.array_equal(np.sort(np.r_[a,b]),np.sort(tr)):
            raise ValueError('partition boundary')
        # Approved P1 selective Fortran/C storage reader reads target bytes only
        # at train rows; all other entries remain NaN and are never decoded.
        p1 = p1_module()
        from teacher_adapter import selective_targets
        y = selective_targets(dataset, len(X), tr.tolist())
        if not np.isnan(y[va]).all(): raise ValueError('outer targets decoded')
        parents = {k:None for k in ('selection_train_oof','selection_valid_pred','train_oof','valid_pred')}
        warm = {s:dict(fit_idx=f.tolist(),query_idx=q.tolist(),entries=[]) for s,f,q in (('selection',a,b),('refit',tr,va))}
        spec = importlib.util.spec_from_file_location('_root_d1_original_learning_ABI', ROOT / 'worker_template.py')
        worker = importlib.util.module_from_spec(spec); spec.loader.exec_module(worker)
        def callback():
            if (ROOT / 'STOP').exists(): raise RuntimeError('user session stop')
            if statistics['resource_violation'] or available_ram() < 5: raise RuntimeError('DEFERRED_RESOURCE_DURING_OWN_COMPUTE')
        phase['name'] = 'internal_selection_then_own_refit'
        selected, final = worker.learning_calls(sm, dict(arm=args.arm), X,y,parents,names,indices,261003,warm,callback)
        if not np.isnan(y[va]).all(): raise ValueError('outer target corruption')
        phase['name'] = 'independent_saved_serving_checks'
        zeroiron = final['model'].stage.reference.predict(X[va])[0]
        if not np.array_equal(zeroiron, final['prediction'][:,0]): raise ValueError('Iron reference changed')
        cold = cold_check(final['model'], X[va], final['prediction'], 'selected_refit')
        # If refit chooses original zero, an explicit synthetic parameter
        # perturbation checks serialization of a nonzero state. This fixture
        # is not an observed learned state, validation candidate or reward.
        extra = None
        if not np.any(final['model'].beta.detach().cpu().numpy()):
            stage = selected['model'].stage
            theta = stage.theta0
            one = sm.clone(theta)
            key = sorted(one)[0]
            with torch.no_grad(): one[key].view(-1)[0] += 1e-6
            if stage.view.normalization is not None:
                beta = torch.zeros(96,dtype=torch.float64); beta[0] = 1e-6
            else: beta = torch.zeros(96,dtype=torch.float64)
            probe = sm.Model(stage,one,beta,args.arm)
            probe_X = X[b[:4]]
            extra = cold_check(probe, probe_X, probe.predict(probe_X), 'nonzero_serialization_fixture')
        for name,digest in gate['source_files'].items():
            if sha(source/name) != digest: raise ValueError('running snapshot source changed')
        report = dict(status='ACTUAL_D1_DEV0_ARM_COMPLETED_PENDING_ROOT_REVIEW',arm=args.arm,
            selected_settings=selected['selected_settings'],selection_curves=selected['curves'],refit_curves=final['curves'],
            selection_diagnostics=selected['diagnostics'],refit_diagnostics=final['diagnostics'],
            cold=cold, extra_nonzero_serialization_fixture=extra, process=identity, seconds=time.monotonic()-tick,
            resources=dict(statistics), outer_targets_decoded=False,outer_scored=False, source_files=gate['source_files'],
            dataset_sha256=gate['dataset_sha256'], protocol_sha256=gate['model_protocol_sha256'],
            candidate_package_created=False, scientific_benefit_established=False)
        save(folder / 'ACTUAL_REPORT.json',report)
        print(json.dumps(dict(status=report['status'],arm=args.arm,settings=report['selected_settings'],seconds=report['seconds'])),flush=True)
        phase['name']='completed'
        return report
    finally:
        finished.set();sampler.join(timeout=6)

if args.cold:
    model,features,output = [pathlib.Path(v).resolve() for v in args.cold]
    if any(STORE.resolve() not in v.parents for v in (model,features,output)): raise ValueError('cold path out of own root')
    np.save(output,sm.Model.load(model).predict(np.load(features,allow_pickle=False)))
else:
    try:run()
    except Exception as exc:
        failure=dict(status='INVALID_D1_ENGINEERING_NO_SCIENTIFIC_NEGATIVE',error=str(exc),traceback=traceback.format_exc(),
            arm=args.arm,outer_targets_decoded=False,outer_scored=False,scientific_benefit_established=False)
        if hasattr(exc,'certificate'): failure['certificate']=exc.certificate
        save(folder / 'ERROR.json',failure)
        raise
