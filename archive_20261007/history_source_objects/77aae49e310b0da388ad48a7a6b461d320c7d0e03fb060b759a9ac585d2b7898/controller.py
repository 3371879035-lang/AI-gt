"""Finite two-wave inner-feedback structural search and blind outer refits.

Observed-prefix replay never fabricates outcomes for unvisited graphs. The local
Bayesian policy works in a declared finite grammar, not arbitrary source editing.
"""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import argparse,json,shutil,subprocess,sys,time,traceback,zipfile,hashlib
from pathlib import Path
from datetime import datetime
import numpy as np,psutil
from common import ROOT,PYTHON,read,write,sha,identity,alive,metric

ORIGIN=Path('D:/AI+钢铁/research/context_dream_20261001/data')
SOURCES=['common.py','models.py','worker.py']

GRAMMAR=[
 dict(id='M_main_control',family='smooth_program',operator='none'),
 dict(id='M_product',family='smooth_program',operator='product'),
 dict(id='M_ratio',family='smooth_program',operator='ratio'),
 dict(id='M_difference',family='smooth_program',operator='difference'),
 dict(id='M_log_ratio',family='smooth_program',operator='log_ratio'),
 dict(id='A_product_attention',family='smooth_attention',operator='product',attention=True),
 dict(id='A_ratio_attention',family='smooth_attention',operator='ratio',attention=True),
 dict(id='A_product_mlp',family='smooth_attention',operator='product',attention=False),
]
INITIAL=['M_main_control','M_product','M_ratio','A_product_mlp']

def prepare():
    if (ROOT/'SESSION.json').exists():raise FileExistsError('Prepared session already exists')
    tests=read(ROOT/'TESTS.json');assert tests['passed']>=4
    snap=ROOT/'snapshot';snap.mkdir();sources={}
    for n in SOURCES:shutil.copy2(ROOT/n,snap/n);sources[n]=sha(snap/n)
    bank=np.load(ORIGIN/'dataset.npz',allow_pickle=False);x,y,ids=bank['X'],bank['y'],bank['ids']
    lineage={};plans={}
    for fold in ('dev0','dev1','dev2'):
        p=ORIGIN/'parents'/fold;meta=read(p/'metadata.json');b=dict(np.load(p/'predictions.npz',allow_pickle=False));tr,va,a,s=[b[k] for k in ('train_idx','valid_idx','selection_train_idx','selection_valid_idx')]
        assert meta['kind']=='canonical_fixed_T2_seven_network_v1'
        assert not set(a)&set(s) and not set(tr)&set(va) and set(tr)==set(a)|set(s)
        # Audit the actual complete T2 ancestry. No outer row may train any component.
        for trace in meta['fit_trace']:
            assert not set(trace['fit_idx'])&set(trace['eval_idx'])
            assert set(trace['fit_idx'])<=set(tr)
        if not np.isfinite(b['valid_pred']).all() or not np.isfinite(b['selection_valid_pred']).all():raise ValueError('Fake/NaN Iron OOF is forbidden')
        inner=ROOT/'data'/f'{fold}_inner.npz';blind=ROOT/'data'/f'{fold}_outer_blind.npz';labels=ROOT/'metrics_only'/f'{fold}.npz';inner.parent.mkdir(exist_ok=True);labels.parent.mkdir(exist_ok=True)
        np.savez_compressed(inner,fit_x=x[a],fit_y=y[a],fit_ids=ids[a],query_x=x[s],query_ids=ids[s],selection_y=y[s],parent_prediction=b['selection_valid_pred'])
        np.savez_compressed(blind,fit_x=x[tr],fit_y=y[tr],fit_ids=ids[tr],query_x=x[va],query_ids=ids[va])
        np.savez_compressed(labels,y=y[va],parent=b['valid_pred'],ids=ids[va])
        lineage[fold]=dict(parent_sha256=sha(p/'predictions.npz'),metadata_sha256=sha(p/'metadata.json'),recipe_hash=meta['parent_recipe_hash'],role='actual canonical local T2, not W07 or C063',outer_labels_physically_absent_from_worker=True)
        plans[fold]=dict(inner=str(inner),outer=str(blind),inner_sha256=sha(inner),outer_sha256=sha(blind))
    given=Path('C:/Users/huani/Desktop/Steel_Final5_20261001_2325/01_Codex1_C063_Bilinear/求放过_bf_tap_predict_round2.zip')
    with zipfile.ZipFile(given) as z:
        assert z.namelist()==['result.csv'];csvsha=hashlib.sha256(z.read('result.csv')).hexdigest()
    write(ROOT/'OFFICIAL_RECEIPT.json',dict(user_reported=True,score=96.5134,wmape_iron=.035057,wmape_time=.034675,split='synthetic_round2_v2',samples=322,candidate='C063_Bilinear',zip_sha256=sha(given),csv_sha256=csvsha,answer_sha256='ef2a5fa946f504b39e952c0d27875e0fd563e0800fdeaa6b85ea1dc82bcc03d7',used_as_training_or_policy_reward=False))
    write(ROOT/'SESSION.json',dict(created=datetime.now().astimezone().isoformat(),sources=sources,snapshot=str(snap),plans=plans,lineage=lineage,grammar=GRAMMAR,initial=INITIAL,max_steps=420,max_feedback_waves=2,query_labels_absent=True,official_score_used=False,test_features_read=False,limits=['Development folds reused historically; not pristine holdout','Canonical T2 control is not W07/C063','Finite structural grammar, not complete Dream-RSI/RRSI','No calibrated noise floor','Bayesian model may prefer failed families; only inner rewards available']))

def job(cfg,fold,stage,wave=0,steps=None):
    s=read(ROOT/'SESSION.json');cfg=dict(cfg,max_steps=s['max_steps']);jid=f'{stage}_{cfg["id"]}_{fold}'
    return dict(id=jid,config=cfg,fold=fold,seed=20261002,stage=stage,wave=wave,fixed_steps=steps,sources=s['sources'],snapshot=s['snapshot'],data=s['plans'][fold][stage],data_sha256=s['plans'][fold][stage+'_sha256'],out=str(ROOT/'results'/jid))

def batch(jobs,tag):
    active={};pending=list(jobs);peak=0;start=time.monotonic();failures=[]
    for j in jobs:
        write(ROOT/'jobs'/(j['id']+'.json'),j)
    while pending or active:
        for n,(p,h,j,ident) in list(active.items()):
            if p.poll() is not None:
                h.close();del active[n]
                if p.returncode:failures.append(n)
                print('finished '+n+' code='+str(p.returncode),flush=True)
        cpu=psutil.cpu_percent(interval=.2);free=psutil.virtual_memory().available/2**30
        if pending and free>5 and cpu<88 and len(active)<max(1,(psutil.cpu_count(logical=False) or 4)-2):
            j=pending.pop(0);dest=Path(j['out'])
            if (dest/'RESULT.json').exists():continue
            if (dest/'RUN.lock').exists() or (dest/'FAILED.json').exists():raise RuntimeError('Existing running/failed job requires diagnosis')
            log=ROOT/'logs'/(j['id']+'.log');log.parent.mkdir(exist_ok=True);h=log.open('w',encoding='utf-8')
            p=subprocess.Popen([str(PYTHON),'-X','utf8','-B',str(Path(j['snapshot'])/'worker.py'),'--job',str(ROOT/'jobs'/(j['id']+'.json'))],cwd=ROOT,stdout=h,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
            active[j['id']]=(p,h,j,identity(p.pid));peak=max(peak,len(active));print('start '+j['id']+' '+str(p.pid),flush=True)
        write(ROOT/'LIVE.json',dict(stage=tag,running={n:ident for n,(_,_,_,ident) in active.items()},queued=len(pending),cpu_percent=cpu,free_gb=free,peak_parallel=peak,elapsed_seconds=time.monotonic()-start,updated=datetime.now().astimezone().isoformat()))
        if (ROOT/'STOP').exists():
            # Own verified identities only. No other session's process is touched.
            for p,h,j,ident in active.values():
                if alive(ident):p.terminate()
            raise RuntimeError('Explicit session STOP')
        time.sleep(.5)
    if failures:raise RuntimeError('Invalid experiments, diagnose first: '+str(failures))
    return dict(jobs=len(jobs),seconds=time.monotonic()-start,peak_parallel=peak)

def inner_records():
    return [read(p) for p in sorted((ROOT/'results').glob('inner_*/RESULT.json'))]
def vector(c):
    return np.array([1,float(c.get('attention',False)),float(c['family']=='smooth_attention')]+[float(c.get('operator')==op) for op in ['product','ratio','difference','log_ratio']],float)
def choose_fold(records,fold):
    records=[r for r in records if r['fold']==fold]
    observed={r['config']['id'] for r in records};unknown=[c for c in GRAMMAR if c['id'] not in observed]
    # Only own-fold inner outcomes enter the policy. Other development inner
    # splits overlap this fold's outer rows and must not choose its graph.
    X=np.stack([vector(r['config']) for r in records]);y=np.array([r['score_delta'] for r in records]);precision=np.eye(X.shape[1])+X.T@X/.25;cov=np.linalg.inv(precision);mean=cov@X.T@y/.25
    ranked=[]
    for c in unknown:
        v=vector(c);mu=float(v@mean);sd=float(np.sqrt(v@cov@v));ranked.append(dict(config=c,posterior_mean=mu,uncertainty=sd,ucb=mu+1.4*sd))
    ranked.sort(key=lambda q:q['ucb'],reverse=True)
    # A real resource allocation decision: do not run the entire preinstalled
    # grammar. The third unseen branch remains unmeasured unless later evidence
    # justifies a separate round. This is a bounded structural policy, not RL.
    chosen=ranked[:2]
    attention=[r for r in ranked if r['config']['family']=='smooth_attention' and r['config'].get('attention')]
    if attention and not any(r['config'].get('attention') for r in chosen):chosen[-1]=attention[0]
    program=dict(branch_order=[r['config']['id'] for r in chosen],unselected=[r['config']['id'] for r in ranked[2:]],batch_width=len(chosen),stop_after_wave=2,uncertainty_weight=1.4,mutation='Actual inner posterior chooses two unseen structural branches and their order; never retune failed seeds')
    return dict(fold=fold,actual_inner_jobs=[r['id'] for r in records],posterior_weights=mean.tolist(),candidates=ranked,policy=program,outer_score_seen=False,other_fold_rewards_seen=False,noise_floor_calibrated=False)
def propose():
    records=inner_records();views=[choose_fold(records,f) for f in ('dev0','dev1','dev2')]
    write(ROOT/'POLICY_UPDATE.json',dict(independent_fold_policies=True,views=views))
    return [dict(next(c for c in GRAMMAR if c['id']==cid),policy_fold=v['fold']) for v in views for cid in v['policy']['branch_order']]

def review_inner():
    records=inner_records();groups={}
    for r in records:groups.setdefault(r['config']['id'],[]).append(r)
    rows=[]
    for key,rr in groups.items():
        rows.append(dict(
            id=key,family=rr[0]['config']['family'],config=rr[0]['config'],
            mean_delta=float(np.mean([r['score_delta'] for r in rr])),
            fold_deltas=[r['score_delta'] for r in rr],steps={r['fold']:r['steps'] for r in rr},
            iron_delta=float(np.mean([r['matched_local_T2']['wmape_iron']-r['metrics']['wmape_iron'] for r in rr])),
            time_delta=float(np.mean([r['matched_local_T2']['wmape_time']-r['metrics']['wmape_time'] for r in rr]))))
    rows.sort(key=lambda r:r['mean_delta'],reverse=True)
    # Preserve at least one candidate per genuinely different family. No veto for
    # dissimilarity or a negative fold; outer confirmation will expose failure.
    selected=[]
    for fold in ('dev0','dev1','dev2'):
        seen=set()
        for r in sorted([r for r in records if r['fold']==fold],key=lambda r:r['score_delta'],reverse=True):
            if r['config']['family'] not in seen:
                selected.append(dict(config=r['config'],fold=fold,steps=r['steps'],source_job=r['id'],inner_delta=r['score_delta']));seen.add(r['config']['family'])
    write(ROOT/'INNER_REVIEW.json',dict(all_configs=rows,frozen_outer_candidates=selected,historically_reused=True,outer_reward_used=False,family_diversity_preserved=True))
    return selected

def policy_replay():
    # Leave-one-fold history views, observed arms only; this does not estimate
    # unknown architecture results or represent independent historical worlds.
    records=inner_records();out=[]
    for held in ('dev0','dev1','dev2'):
        history=[r for r in records if r['fold']!=held];target=[r for r in records if r['fold']==held]
        X=np.stack([vector(r['config']) for r in history]);y=np.array([r['score_delta'] for r in history]);w=np.linalg.solve(np.eye(X.shape[1])+X.T@X/.25,X.T@y/.25)
        ranking=sorted(target,key=lambda r:float(vector(r['config'])@w),reverse=True);static=sorted(target,key=lambda r:r['config']['id'])
        budget=3
        out.append(dict(held_view=held,history_jobs=[r['id'] for r in history],replay_known_jobs=[r['id'] for r in ranking[:budget]],learned_best=max(r['score_delta'] for r in ranking[:budget]),static_best=max(r['score_delta'] for r in static[:budget]),same_actual_probes=budget,unknown_outcomes_fabricated=False))
    write(ROOT/'POLICY_REPLAY.json',dict(related_fold_views=True,completed_history_diagnostic_only=True,views=out))

def outer_review(jobs):
    results=[]
    for j in jobs:
        out=Path(j['out']);r=read(out/'RESULT.json')
        if sha(out/'model.pkl')!=r['model_sha256'] or sha(out/'prediction.npz')!=r['prediction_sha256']:raise ValueError('Frozen outer hash changed')
        d=np.load(ROOT/'metrics_only'/(j['fold']+'.npz'));p=np.load(out/'prediction.npz');assert np.array_equal(d['ids'],p['query_ids'])
        m=metric(d['y'],p['prediction']);parent=metric(d['y'],d['parent'])
        results.append(dict(id=j['id'],family=j['config']['family'],fold=j['fold'],steps=r['steps'],metrics=m,matched_local_T2=parent,score_delta=m['score']-parent['score'],prediction_sha256=r['prediction_sha256']))
    groups={}
    for r in results:groups.setdefault(r['family'],[]).append(r)
    summary=sorted([dict(family=k,mean_delta=float(np.mean([r['score_delta'] for r in rs])),folds=rs) for k,rs in groups.items()],key=lambda r:r['mean_delta'],reverse=True)
    write(ROOT/'OUTER_REVIEW.json',dict(local_only=True,actual_T2_comparison=True,compared_with_official=False,development_reused=True,query_labels_absent_from_refit=True,families=summary))
    return summary

def run():
    fd=os.open(ROOT/'DRIVER.lock',os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd)
    write(ROOT/'DRIVER.json',dict(identity=identity(os.getpid()),started=datetime.now().astimezone().isoformat()))
    try:
        s=read(ROOT/'SESSION.json');initial=[c for c in GRAMMAR if c['id'] in INITIAL]
        first=batch([job(c,f,'inner',1) for c in initial for f in s['plans']],'inner_wave1')
        write(ROOT/'WAVE1_COMPLETED.json',first);new=propose()
        second=batch([job(c,c['policy_fold'],'inner',2) for c in new],'inner_feedback_wave2');write(ROOT/'WAVE2_COMPLETED.json',second)
        selected=review_inner();policy_replay()
        refs=[job(c['config'],c['fold'],'outer',3,c['steps']) for c in selected]
        write(ROOT/'OUTER_FREEZE.json',dict(jobs=refs,all_graph_epoch_frozen_before_labels=True));third=batch(refs,'outer_blind')
        summary=outer_review(refs)
        write(ROOT/'REPORT.json',dict(status='completed',waves=[first,second,third],best_local_family=summary[0],all_scores_local_only=True,official_score_used=False,new_submission_exported=False,completed=datetime.now().astimezone().isoformat()))
    except Exception:write(ROOT/'DRIVER_FAILED.json',dict(traceback=traceback.format_exc()));raise
    finally:(ROOT/'DRIVER.lock').unlink(missing_ok=True)
def snapshot():
    d=read(ROOT/'DRIVER.json') if (ROOT/'DRIVER.json').exists() else None
    print(json.dumps(dict(driver_alive=bool(d and alive(d['identity'])),live=read(ROOT/'LIVE.json') if (ROOT/'LIVE.json').exists() else None,completed_inner=len(list((ROOT/'results').glob('inner_*/RESULT.json'))),completed_outer=len(list((ROOT/'results').glob('outer_*/RESULT.json'))),failures=[str(p) for p in (ROOT/'results').glob('*/FAILED.json')],finished=(ROOT/'REPORT.json').exists()),ensure_ascii=False,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','run','snapshot']);a=p.parse_args();globals()[a.mode]()
