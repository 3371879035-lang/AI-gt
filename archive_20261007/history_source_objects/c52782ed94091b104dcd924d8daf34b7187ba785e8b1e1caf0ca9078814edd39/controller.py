"""Finite complementary-head gradient line, with exact actual legacy controls."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import argparse,hashlib,json,pickle,shutil,subprocess,time,traceback
from pathlib import Path
from datetime import datetime
import numpy as np,psutil
ROOT=Path(__file__).resolve().parent
OLD=Path('D:/AI+钢铁/research/bold_search_20261002/column_origin_v32')
METRIC_ROOT=Path('D:/AI+钢铁/research/aggressive_origin_20261002/joint_kernel_v5/metrics_only')
ROOT_SETTINGS=ROOT.parent/'SETTINGS.json'
PYTHON=Path('D:/python/python.exe')
SOURCES=['rfr_model.py','legacy_rfr.py','worker.py','full_export.py','metrics.py']
LEGACY_PHASE=ROOT.parent/'history_mechanism'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.partial')
    tmp.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    for attempt in range(5):
        try:os.replace(tmp,p);return
        except PermissionError:
            if attempt==4:raise
            time.sleep(.05)
def identity(pid):
    p=psutil.Process(pid);return dict(pid=pid,created=p.create_time(),exe=p.exe(),cmdline=p.cmdline())
def alive(d):
    try:
        p=psutil.Process(d['pid'])
        if p.create_time()!=d['created']:return False
        return p.exe()==d['exe'] and p.cmdline()==d['cmdline']
    except(psutil.Error,OSError):return False
class OwnStop(RuntimeError):pass
def start_allowed(cpu,free,settings,stopped=False):
    return not stopped and cpu<=float(settings.get('CPU_percent_start_limit',92.)) and free>=float(settings.get('free_RAM_start_min_GiB',3.))
def stop_reason(settings):
    if (ROOT/'STOP').exists():return 'own_STOP_requested'
    deadline=settings.get('deadline_beijing','2026-10-03T11:00:00+08:00')
    if time.time()>=datetime.fromisoformat(deadline).timestamp():return 'authorized_deadline_reached'
    return None
def stop_own(active,owned_identities,reason):
    stopped=[]
    for name,(p,log,j) in active.items():
        ident=owned_identities[name]
        if alive(ident):
            p.terminate();stopped.append(dict(job=name,identity=ident))
    for name,(p,log,j) in active.items():
        try:p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            if alive(owned_identities[name]):p.kill()
        log.close()
    write(ROOT/'STOPPED.json',dict(reason=reason,own_processes_only=True,stopped=stopped,at=datetime.now().astimezone().isoformat()))
    raise OwnStop(reason)
def grammar():
    common=dict(width=64,random_features=128,check_every=1,risk='smooth_absolute',max_layers=64)
    return [dict(common,id='RFR_absolute',mechanism='representation'),
            dict(common,id='RFR_crossfit',mechanism='crossfit_representation')]

def history_artifact(path):
    d=read(path/'RESULT.json');pred=path/'prediction.npz';model=path/'model.pkl';curves=path/'CURVES.json'
    if sha(pred)!=d['prediction_sha256'] or sha(model)!=d['model_sha256']:raise ValueError('Historical artifact changed')
    if d.get('curves_sha256') and sha(curves)!=d['curves_sha256']:raise ValueError('Historical curves changed')
    return dict(result=str(path/'RESULT.json'),result_sha256=sha(path/'RESULT.json'),prediction=str(pred),prediction_sha256=sha(pred),
                model=str(model),model_sha256=sha(model),curves=str(curves),curves_sha256=sha(curves),id=d['id'],steps=d['steps'],config=d['config'])
def prepare():
    if (ROOT/'SESSION.json').exists():raise FileExistsError('Session already frozen')
    if not all(read(ROOT/'TESTS.json')['checks'].values()):raise ValueError('Necessary checks failed')
    if read(ROOT/'ACTUAL_FIT_GATE.json')['model_sha256']!=sha(ROOT/'rfr_model.py'):raise ValueError('Changed model after actual FIT gate')
    legacy=read(LEGACY_PHASE/'SESSION.json')
    if sha(ROOT/'legacy_rfr.py')!=legacy['sources']['rfr_model.py']:raise ValueError('Legacy source drift')
    if not read(LEGACY_PHASE/'AUDIT_COMPLETED.json')['passed']:raise ValueError('Legacy independent audit incomplete')
    old=read(OLD/'SESSION.json');snap=ROOT/'snapshot';snap.mkdir();sources={}
    for n in SOURCES:shutil.copy2(ROOT/n,snap/n);sources[n]=sha(snap/n)
    plans={};historical={};metricrefs={}
    for fold,oldplan in old['plans'].items():
        plans[fold]={}
        for stage in ('inner','outer'):
            source=Path(oldplan[stage])
            if sha(source)!=oldplan[stage+'_sha256']:raise ValueError('Changed actualV32 capsule')
            with np.load(source,allow_pickle=False) as a:
                expected={'fit_x','fit_y','fit_ids','query_x','query_ids'}
                if stage=='inner':expected|={'selection_y','parent_prediction'}
                if set(a.files)!=expected:raise ValueError('Forbidden historical capsule schema')
                d={k:a[k].copy() for k in a.files}
            if set(d['fit_ids'])&set(d['query_ids']):raise ValueError('Historical FIT/query overlap')
            # Physically remove both parent prediction slots, even on FIT.
            d['fit_x']=d['fit_x'][:,:22].copy();d['query_x']=d['query_x'][:,:22].copy()
            dest=ROOT/'data'/f'{fold}_{stage}.npz';dest.parent.mkdir(exist_ok=True);np.savez_compressed(dest,**d)
            plans[fold][stage]=str(dest);plans[fold][stage+'_sha256']=sha(dest)
            plans[fold][stage+'_original_V32_capsule_sha256']=sha(source)
        ref=METRIC_ROOT/(fold+'.npz')
        if sha(ref)!=old['metrics_only_sha256'][fold]:raise ValueError('Changed frozen metric reference')
        metricrefs[fold]=dict(path=str(ref),sha256=sha(ref))
        controls={name:history_artifact(OLD/'results'/f'inner_{name}_{fold}') for name in ('T_actual_T2','T_magnitude_time','T_magnitude_dual')}
        selected=max(controls,key=lambda name:read(controls[name]['result'])['metrics']['score'])
        parent_inner=controls[selected]
        outerpath=OLD/'results'/f'outer_{selected}_{fold}'
        if not (outerpath/'RESULT.json').exists():
            if parent_inner['steps']!=0:raise ValueError('Missing actual historical selected nonzero outer')
            outerpath=OLD/'results'/f'outer_T_actual_T2_{fold}'
        parent_outer=history_artifact(outerpath)
        historical[fold]=dict(controls_inner=controls,strongest_by_actual_own_inner=selected,strong_inner=parent_inner,
                              strong_outer=parent_outer,T2_outer=history_artifact(OLD/'results'/f'outer_T_actual_T2_{fold}'),
                              no_outer_used_to_choose_strong_reference=True)
    write(ROOT/'SESSION.json',dict(created=datetime.now().astimezone().isoformat(),sources=sources,snapshot=str(snap),plans=plans,
          grammar=grammar(),seed=20261003,max_workers=1,one_thread_per_worker=True,max_total_requested_by_root=14,
          metric_refs=metricrefs,historical=historical,original_confirmation_used=False,development_folds_reused=True,
          official_scores_used_for_training=False,external_weights_used=False,teacher_slots_physically_removed=True,
          legacy_representation_controls={fold:{stage:history_artifact(LEGACY_PHASE/'results'/f'{stage}_RFR_absolute_{fold}') for stage in ('inner','outer')} for fold in plans},
          head_exclusion_not_end_to_end_honesty=True,no_seed_width_ridge_or_depth_sweep=True,
          controller_sha256=sha(Path(__file__))))
    write(ROOT/'PHASE.json',dict(status='prepared_not_running',inner_completed=0,outer_completed=0))
def job(cfg,fold,stage,steps=None,prefix=None):
    s=read(ROOT/'SESSION.json');jid=f'{stage}_{cfg["id"]}_{fold}'
    if stage=='inner' and cfg['max_layers']==128:jid+='_deep128'
    d=dict(id=jid,fold=fold,stage=stage,config=cfg,seed=s['seed'],fixed_steps=steps,sources=s['sources'],
           data=s['plans'][fold][stage],data_sha256=s['plans'][fold][stage+'_sha256'],out=str(ROOT/'results'/jid))
    if prefix:d.update(rebuild_prefix=str(prefix),rebuild_prefix_sha256=sha(prefix))
    return d
def batch(jobs,stage):
    pending=list(jobs);active={};peak=0;owned_identities={}
    for j in jobs:write(ROOT/'jobs'/(j['id']+'.json'),j)
    while pending or active:
        settings=read(ROOT_SETTINGS) if ROOT_SETTINGS.exists() else {}
        reason=stop_reason(settings)
        if reason:stop_own(active,owned_identities,reason)
        for name,(p,log,j) in list(active.items()):
            if p.poll() is not None:
                log.close();del active[name]
                if p.returncode:raise RuntimeError('Worker failed '+name)
        free=psutil.virtual_memory().available/2**30;cpu=psutil.cpu_percent(interval=.05)
        reason=stop_reason(settings)
        if reason:stop_own(active,owned_identities,reason)
        if pending and len(active)<1 and start_allowed(cpu,free,settings):
            j=pending.pop(0);out=Path(j['out'])
            if (out/'RESULT.json').exists():
                r=read(out/'RESULT.json')
                if r['config']!=j['config'] or r['data_sha256']!=j['data_sha256']:raise ValueError('Existing completed job mismatch')
                continue
            if (out/'FAILED.json').exists() or (out/'RUN.lock').exists():raise ValueError('Failed/running job requires diagnosis, not duplicate')
            reason=stop_reason(settings)
            if reason:stop_own(active,owned_identities,reason)
            logfile=ROOT/'logs'/(j['id']+'.log');logfile.parent.mkdir(exist_ok=True);log=logfile.open('w',encoding='utf-8')
            p=subprocess.Popen([str(PYTHON),'-X','utf8','-B',str(Path(read(ROOT/'SESSION.json')['snapshot'])/'worker.py'),
                  '--job',str(ROOT/'jobs'/(j['id']+'.json'))],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
                  creationflags=(subprocess.CREATE_NO_WINDOW|subprocess.BELOW_NORMAL_PRIORITY_CLASS) if os.name=='nt' else 0)
            active[j['id']]=(p,log,j);owned_identities[j['id']]=identity(p.pid);peak=max(peak,len(active))
        write(ROOT/'LIVE.json',dict(stage=stage,running={name:identity(p.pid) for name,(p,_,_) in active.items() if p.poll() is None},
             queued=len(pending),free_gb=free,peak_workers=peak,updated=datetime.now().astimezone().isoformat()))
        live=read(ROOT/'LIVE.json');live.update(cpu_percent=cpu,at=datetime.now().astimezone().isoformat(),
             start_gate=dict(CPU_percent_start_limit=float(settings.get('CPU_percent_start_limit',92.)),free_RAM_start_min_GiB=float(settings.get('free_RAM_start_min_GiB',3.))))
        write(ROOT/'LIVE.json',live)
        time.sleep(.1)
def freeze_outer():
    s=read(ROOT/'SESSION.json');choices=[]
    for fold in s['plans']:
        for cfg in s['grammar']:
            deep=ROOT/'results'/f'inner_{cfg["id"]}_{fold}_deep128'
            source=deep if (deep/'RESULT.json').exists() else ROOT/'results'/f'inner_{cfg["id"]}_{fold}'
            r=read(source/'RESULT.json');curves=read(source/'CURVES.json')
            if r['steps'] not in [int(c['step']) for c in curves]:raise ValueError('Selected depth not completed')
            choices.append(dict(fold=fold,config=r['config'],steps=r['steps'],source_job=r['id'],source_result=str(source/'RESULT.json'),
                  source_result_sha256=sha(source/'RESULT.json'),source_curves_sha256=sha(source/'CURVES.json')))
    write(ROOT/'OUTER_FREEZE.json',dict(selected=choices,session_sha256=sha(ROOT/'SESSION.json'),sources=s['sources'],
          freeze_completed_before_outer_evaluation=True,outer_reward_used=False))
    return choices
def pre_metric_gate():
    s=read(ROOT/'SESSION.json');frozen=read(ROOT/'OUTER_FREEZE.json')
    if frozen['session_sha256']!=sha(ROOT/'SESSION.json'):raise ValueError('Changed frozen session')
    import sys
    sys.path.insert(0,s['snapshot'])
    for name,digest in s['sources'].items():
        if sha(Path(s['snapshot'])/name)!=digest:raise ValueError('Changed frozen model/worker source')
    rows=[]
    for choice in frozen['selected']:
        out=ROOT/'results'/f'outer_{choice["config"]["id"]}_{choice["fold"]}';r=read(out/'RESULT.json')
        if r['sources']!=s['sources'] or r['config']!=choice['config'] or r['steps']!=choice['steps']:raise ValueError('Changed frozen outer graph/depth')
        if not r['query_labels_physically_absent'] or not r['save_load_exact']:raise ValueError('Blind protocol failed')
        for name,field in [('model.pkl','model_sha256'),('prediction.npz','prediction_sha256'),('CURVES.json','curves_sha256')]:
            if sha(out/name)!=r[field]:raise ValueError('Outer artifact mismatch')
        d=dict(np.load(s['plans'][choice['fold']]['outer'],allow_pickle=False));p=dict(np.load(out/'prediction.npz',allow_pickle=False))
        if sha(s['plans'][choice['fold']]['outer'])!=s['plans'][choice['fold']]['outer_sha256']:raise ValueError('Changed blind capsule')
        if set(d)!={'fit_x','fit_y','fit_ids','query_x','query_ids'} or d['query_x'].shape[1]!=22 or set(d['fit_ids'])&set(d['query_ids']):raise ValueError('Outer capsule isolation changed')
        if not np.array_equal(d['query_ids'],p['query_ids']):raise ValueError('Outer prediction IDs changed')
        model=pickle.loads((out/'model.pkl').read_bytes())
        if not np.array_equal(model.predict(d['query_x']),p['prediction']):raise ValueError('Saved outer inference changed')
        if sha(choice['source_result'])!=choice['source_result_sha256']:raise ValueError('Inner recipe source changed')
        if sha(Path(choice['source_result']).with_name('CURVES.json'))!=choice['source_curves_sha256']:raise ValueError('Inner completed curve changed')
        rows.append(dict(id=r['id'],model_sha256=r['model_sha256'],prediction_sha256=r['prediction_sha256']))
    # Validate actual historical controls before opening any outer truth.
    controls=[]
    for fold,h in s['historical'].items():
        qids=np.load(s['plans'][fold]['outer'],allow_pickle=False)['query_ids']
        oldplan=read(OLD/'SESSION.json')['plans'][fold]
        if sha(oldplan['outer'])!=oldplan['outer_sha256']:raise ValueError('Changed original actualT2 capsule')
        lawful_t2_query=np.load(oldplan['outer'],allow_pickle=False)['query_x'][:,22:]
        for name in ('strong_outer','T2_outer'):
            ref=h[name];r=read(ref['result'])
            if sha(ref['result'])!=ref['result_sha256'] or sha(ref['prediction'])!=ref['prediction_sha256'] or sha(ref['model'])!=ref['model_sha256']:raise ValueError('Historical control artifact changed')
            p=dict(np.load(ref['prediction'],allow_pickle=False))
            if not np.array_equal(p['query_ids'],qids):raise ValueError('Historical control split changed')
            if name=='T2_outer' and not np.array_equal(p['prediction'],lawful_t2_query):raise ValueError('Actual historical T2 changed')
            controls.append(dict(fold=fold,role=name,source_job=ref['id'],result_sha256=ref['result_sha256'],prediction_sha256=ref['prediction_sha256']))
    legacy_checks=[]
    for fold,by_stage in s['legacy_representation_controls'].items():
        for stage,ref in by_stage.items():
            new=ROOT/'results'/f'{stage}_RFR_absolute_{fold}';r=read(new/'RESULT.json');oldr=read(ref['result'])
            if sha(ref['result'])!=ref['result_sha256'] or sha(ref['curves'])!=ref['curves_sha256']:raise ValueError('Historical complete prefix changed')
            if r['config']!=oldr['config'] or r['steps']!=oldr['steps'] or read(new/'CURVES.json')!=read(ref['curves']):raise ValueError('Actual legacy full trajectory differs')
            p=dict(np.load(new/'prediction.npz',allow_pickle=False));op=dict(np.load(ref['prediction'],allow_pickle=False))
            if not all(np.array_equal(p[k],op[k]) for k in p):raise ValueError('Actual legacy prediction/IDs differ')
            legacy_checks.append(dict(fold=fold,stage=stage,complete_trajectory_prediction_ID_depth_exact=True,source_job=ref['id'],source_result_sha256=ref['result_sha256']))
    write(ROOT/'PRE_METRIC_GATE.json',dict(passed=True,blind_artifacts=rows,historical_controls=controls,all_blind_complete=True,
          query_truth_opened=False,actual_legacy_full_trajectory_checks=legacy_checks,source_and_saved_inference_checked=True,gate_timestamp=datetime.now().astimezone().isoformat()))
def run():
    if not (ROOT/'SESSION.json').exists():raise RuntimeError('Prepare/freeze first')
    if (ROOT/'COMPLETED.json').exists():raise FileExistsError('Completed finite stage must not restart')
    s=read(ROOT/'SESSION.json')
    if sha(Path(__file__))!=s['controller_sha256']:raise ValueError('Changed controller after freeze')
    lock=ROOT/'DRIVER.lock';fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd)
    write(ROOT/'DRIVER.json',identity(os.getpid()))
    try:
        batch([job(cfg,fold,'inner') for fold in s['plans'] for cfg in s['grammar']],'fixed64_inner')
        choices=freeze_outer();batch([job(c['config'],c['fold'],'outer',steps=c['steps']) for c in choices],'frozen_blind_outer')
        pre_metric_gate()
        subprocess.run([str(PYTHON),'-X','utf8','-B',str(Path(s['snapshot'])/'metrics.py'),'--phase',str(ROOT)],check=True,
             creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        write(ROOT/'COMPLETED.json',dict(status='finite_inner_and_blind_outer_completed',inner_jobs=6,outer_jobs=6,
              scientific_limits=['Development folds reused','No calibrated noise floor','No official score gain claimed']))
        write(ROOT/'PHASE.json',dict(status='finite_completed_pending_root_review',inner_completed=6,outer_completed=6))
    except OwnStop as e:
        write(ROOT/'PHASE.json',dict(status='ended_at_authorized_stop',reason=str(e)))
    except Exception:
        write(ROOT/'DRIVER_FAILED.json',dict(traceback=traceback.format_exc()));raise
    finally:lock.unlink(missing_ok=True)
def snapshot():
    jobs=[read(p) for p in (ROOT/'results').glob('*/RESULT.json')];driver=read(ROOT/'DRIVER.json') if (ROOT/'DRIVER.json').exists() else None
    d=dict(stage=read(ROOT/'LIVE.json') if (ROOT/'LIVE.json').exists() else None,driver=driver,driver_alive=alive(driver) if driver else False,
           completed=(ROOT/'COMPLETED.json').exists(),failed=(ROOT/'DRIVER_FAILED.json').exists(),inner_completed=sum(r['stage']=='inner' for r in jobs),
           outer_completed=sum(r['stage']=='outer' for r in jobs),worker_failed_count=len(list((ROOT/'results').glob('*/FAILED.json'))))
    print(json.dumps(d,ensure_ascii=False,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=('prepare','run','snapshot'));a=p.parse_args();{'prepare':prepare,'run':run,'snapshot':snapshot}[a.command]()
