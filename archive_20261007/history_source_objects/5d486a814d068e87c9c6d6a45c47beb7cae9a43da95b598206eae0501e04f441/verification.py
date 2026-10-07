"""Freeze completed own-inner evidence, blind refit jobs, then isolated metrics.

No exploration module imports this file. Metric truth is only opened after every
frozen blind output and historical control has passed an independent hash gate.
"""
import argparse,hashlib,json,os,subprocess,sys,time
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
PYTHON=Path('D:/python/python.exe')
OLD=Path('D:/AI+钢铁/research/bold_search_20261002/column_origin_v32')
METRIC_ROOT=Path('D:/AI+钢铁/research/aggressive_origin_20261002/joint_kernel_v5/metrics_only')

def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.partial')
    tmp.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8');os.replace(tmp,p)
def npz(p):
    with np.load(p,allow_pickle=False) as d:return {k:d[k].copy() for k in d.files}
def require(ok,reason):
    if not ok:raise ValueError(reason)
def score(y,p):
    require(y.shape==p.shape and y.shape[1]==2 and np.isfinite(p).all(),'Metric shape')
    w=np.abs(y-p).sum(0)/np.abs(y).sum(0)
    return dict(wmape_iron=float(w[0]),wmape_time=float(w[1]),score=float(100-50*w.sum()))
def source_gate(session):
    for name,digest in session['sources'].items():require(sha(Path(session['snapshot'])/name)==digest,'Frozen worker source '+name)
def chosen_result(path,session):
    p=Path(path);r=read(p);require(r['stage']=='inner' and r['sources']==session['sources'],'Actual own-inner source')
    require(r['data_sha256']==session['plans'][r['fold']]['inner_sha256'],'Actual own-inner data')
    require(0<=r['steps']<=r['completed_steps']<=r['config']['max_steps'],'Selected completed point')
    for name,key in [('model.pkl','model_sha256'),('prediction.npz','prediction_sha256'),('CURVES.json','curves_sha256'),('STAGES.json','stage_events_sha256')]:
        require(sha(p.parent/name)==r[key],'Changed completed inner artifact '+name)
    require(sha(r['checkpoint_path'])==r['checkpoint_sha256'],'Changed completed continuation')
    curves=read(p.parent/'CURVES.json');selected=[c for c in curves if c['step']==r['steps']]
    require(selected and selected[-1]['selection']['score']==r['metrics']['score'],'Selected point must be own-inner best completed point')
    packet=p.parents[2]/'jobs'/(r['id']+'.json')
    require(packet.is_file(),'Actual launched job packet is required')
    launched=read(packet)
    require(launched['seed']==session['seed'] and launched['config']==r['config'] and launched['sources']==r['sources'] and launched['data_sha256']==r['data_sha256'],'Actual launch seed/source/config binding')
    require(launched['target_steps']==r['completed_steps'] and launched['stage']=='inner','Completed actual launch budget')
    r['job_packet']=str(packet);r['job_packet_sha256']=sha(packet)
    return r
def freeze(run_dir,destination,mode='winner',minimum_steps=8192):
    require(minimum_steps>=8192,'Cold deepening observation grace is at least 8192')
    dest=Path(destination);require(not (dest/'OUTER_FREEZE.json').exists(),'Do not overwrite a freeze')
    session=read(ROOT/'SESSION.json');source_gate(session)
    state=read(Path(run_dir)/'STATE.json');available=[]
    for key,row in state['jobs'].items():
        if not row.get('last_result') or int(row.get('completed_steps',0))<minimum_steps:continue
        path=Path(row['last_result']);r=chosen_result(path,session)
        require(r['completed_steps']==row['completed_steps'],'Recorded state/result mismatch')
        available.append(dict(source_job=key,source_result=str(path),source_result_sha256=sha(path),**r))
    require({r['fold'] for r in available}=={'dev0','dev1','dev2'},'Need completed eligible evidence on all three folds')
    if mode=='winner':
        selected=[max([r for r in available if r['fold']==f],key=lambda x:x['metrics']['score']) for f in ('dev0','dev1','dev2')]
    else:selected=available
    # Historical strong baseline is selected with historical own-inner evidence;
    # there is no max over new outer scores.
    prior_freeze=read(OLD/'OUTER_FREEZE.json');controls=[];metric_hashes={}
    for fold in ('dev0','dev1','dev2'):
        choice=next(c for c in prior_freeze['selected'] if c['fold']==fold and c['role']=='previous_winner')
        prior=OLD/'results'/('outer_'+choice['config']['id']+'_'+fold)
        receipt=read(prior/'RESULT.json')
        require(receipt['config']==choice['config'] and receipt['steps']==choice['steps'],'Actual historical strong matched recipe')
        controls.append(dict(fold=fold,kind='own_inner_selected_historical_T2_or_forest',config=choice['config'],steps=choice['steps'],
            source_job=choice['source_job'],result=str(prior/'RESULT.json'),result_sha256=sha(prior/'RESULT.json'),
            prediction=str(prior/'prediction.npz'),prediction_sha256=receipt['prediction_sha256'],
            model=str(prior/'model.pkl'),model_sha256=receipt['model_sha256'],sources=receipt['sources'],
            data_sha256=receipt['data_sha256']))
        metric_hashes[fold]=sha(METRIC_ROOT/(fold+'.npz'))
        require(metric_hashes[fold]==read(OLD/'SESSION.json')['metrics_only_sha256'][fold],'Actual historical metric container hash')
    jobs=[]
    for r in selected:
        fold=r['fold'];plan=session['plans'][fold];jid='outer_'+r['config']['id']+'_'+fold
        job=dict(id=jid,fold=fold,stage='outer',config=r['config'],target_steps=r['steps'],parent_checkpoint=None,
            seed=session['seed'],resource_threads=1,sources=session['sources'],snapshot=session['snapshot'],
            data=plan['outer'],data_sha256=plan['outer_sha256'],out=str(dest/'results'/jid))
        write(dest/'jobs'/(jid+'.json'),job);jobs.append(job)
    frozen=dict(created_epoch=time.time(),mode=mode,minimum_observed_steps=minimum_steps,
        worker_session_sha256=sha(ROOT/'SESSION.json'),worker_session=str(ROOT/'SESSION.json'),
        pipeline_source=str(Path(__file__)),pipeline_source_sha256=sha(__file__),
        source_hashes=session['sources'],selected=selected,jobs=jobs,controls=controls,metric_only_hashes=metric_hashes,
        graph_steps_frozen_before_outer=True,outer_reward=False,development_folds_reused=True,
        original_confirmation_used=False,whole_original_689_confirmation_not_opened=True,official_score_used=False)
    write(dest/'OUTER_FREEZE.json',frozen)
    write(dest/'PREPARED_OUTER_JOBS.json',dict(jobs=jobs,training_started=False))
    return dict(status='blind_refit_jobs_prepared_not_run',jobs=len(jobs),freeze=str(dest/'OUTER_FREEZE.json'))
def gate(directory):
    directory=Path(directory);f=read(directory/'OUTER_FREEZE.json');require(sha(f['pipeline_source'])==f['pipeline_source_sha256'],'Verification source')
    require(sha(__file__)==f['pipeline_source_sha256'],'Executing verification source differs')
    require(sha(f['worker_session'])==f['worker_session_sha256'],'Frozen worker session')
    s=read(f['worker_session']);source_gate(s);checked=[]
    for selected in f['selected']:
        require(sha(selected['source_result'])==selected['source_result_sha256'],'Frozen own-inner result changed')
        require(sha(selected['job_packet'])==selected['job_packet_sha256'],'Frozen launch packet changed')
    for job in f['jobs']:
        out=Path(job['out']);r=read(out/'RESULT.json');d=npz(job['data']);p=npz(out/'prediction.npz')
        require(set(d)=={'fit_x','fit_y','fit_ids','query_x','query_ids'} and not(set(d['fit_ids'])&set(d['query_ids'])),'Physical blind input gate')
        require(sha(job['data'])==job['data_sha256']==r['data_sha256'],'Blind data hash')
        require(r['sources']==f['source_hashes'] and r['config']==job['config'] and r['steps']==job['target_steps']==r['completed_steps'],'Frozen blind graph/step')
        require(r['outer_query_labels_physically_absent'] and r['save_load_exact'] and r['CPU_only'],'Worker engineering flags')
        require('metrics' not in r and 'inner_score' not in r,'Blind worker must not score outer')
        for name,key in [('model.pkl','model_sha256'),('prediction.npz','prediction_sha256'),('CURVES.json','curves_sha256'),('STAGES.json','stage_events_sha256')]:require(sha(out/name)==r[key],'Blind artifact hash '+name)
        require(np.array_equal(p['query_ids'],d['query_ids']) and np.isfinite(p['prediction']).all() and (p['prediction']>0).all(),'Blind prediction IDs')
        if job['config']['origin']=='time':require(np.array_equal(p['prediction'][:,0],d['query_x'][:,22]),'Old Iron exact')
        checked.append(dict(job=job['id'],result=str(out/'RESULT.json'),result_sha256=sha(out/'RESULT.json'),prediction_sha256=sha(out/'prediction.npz')))
    for c in f['controls']:
        require(sha(c['result'])==c['result_sha256'] and sha(c['prediction'])==c['prediction_sha256'] and sha(c['model'])==c['model_sha256'],'Historical strong control artifacts')
        r=read(c['result']);require(r['config']==c['config'] and r['steps']==c['steps'] and r['sources']==c['sources'],'Historical actual recipe identity')
        require(c['data_sha256']==s['plans'][c['fold']]['outer_sha256'],'Historical same-fold data hash')
        prior_session=read(OLD/'SESSION.json')
        for name,h in c['sources'].items():require(sha(Path(prior_session['snapshot'])/name)==h,'Historical frozen source')
        p=npz(c['prediction']);d=npz(s['plans'][c['fold']]['outer']);require(np.array_equal(p['query_ids'],d['query_ids']),'Historical same-fold query IDs')
        # Actual T2 in the blind capsule is a control prediction, never truth.
        t2=OLD/'results'/('outer_T_actual_T2_'+c['fold']);t2r=read(t2/'RESULT.json')
        require(sha(t2/'prediction.npz')==t2r['prediction_sha256'] and sha(t2/'model.pkl')==t2r['model_sha256'],'Actual T2 artifact')
        t2p=npz(t2/'prediction.npz');require(np.array_equal(t2p['query_ids'],d['query_ids']) and np.array_equal(t2p['prediction'],d['query_x'][:,22:24]),'Actual T2 blind control exact')
    record=dict(passed=True,query_truth_not_opened=True,all_blind_artifact_hashes=True,
        frozen_graph_steps=True,historical_same_fold_T2_forest_controls=True,
        outer_freeze_sha256=sha(directory/'OUTER_FREEZE.json'),checked=checked)
    write(directory/'PRE_METRIC_GATE.json',record);return record
def metrics(directory):
    directory=Path(directory);before=read(directory/'PRE_METRIC_GATE.json')
    require(before['passed'] and before['query_truth_not_opened'],'Physical gate first')
    f=read(directory/'OUTER_FREEZE.json');require(before['outer_freeze_sha256']==sha(directory/'OUTER_FREEZE.json'),'Metric freeze changed')
    # Recheck every hash without truth, in this independent interpreter.
    gate(directory);s=read(f['worker_session']);rows=[]
    for job in f['jobs']:
        fold=job['fold'];truth=METRIC_ROOT/(fold+'.npz');require(sha(truth)==f['metric_only_hashes'][fold],'Metric-only truth identity')
        d=npz(truth);p=npz(Path(job['out'])/'prediction.npz');control=next(c for c in f['controls'] if c['fold']==fold);strong=npz(control['prediction'])
        require(np.array_equal(d['ids'],p['query_ids']) and np.array_equal(d['ids'],strong['query_ids']),'Metric row identity')
        blind=npz(s['plans'][fold]['outer']);require(np.array_equal(d['parent'],blind['query_x'][:,22:24]),'Truth container parent exact')
        m=score(d['y'],p['prediction']);t=score(d['y'],d['parent']);b=score(d['y'],strong['prediction'])
        rows.append(dict(id=job['id'],fold=fold,config=job['config'],steps=job['target_steps'],metrics=m,
            actual_local_T2=t,actual_historical_own_inner_winner=b,delta_vs_T2=m['score']-t['score'],
            delta_vs_actual_strong=m['score']-b['score'],frozen_before_truth=True))
    review=dict(status='matched_blind_outer_diagnostic_completed',rows=rows,process_id=os.getpid(),
        outer_truth_not_used_for_training_selection=True,outer_feedback_to_controller=False,
        reused_development_evidence=True,official_score=None,original_confirmation_used=False)
    write(directory/'OUTER_REVIEW.json',review);return review
def review(directory):
    gate(directory)
    result=subprocess.run([str(PYTHON),'-X','utf8','-B',str(Path(__file__)),'metrics','--directory',str(directory)],capture_output=True,text=True,encoding='utf-8',timeout=180)
    require(result.returncode==0,'Independent metric process failed: '+result.stderr[-4000:])
    return read(Path(directory)/'OUTER_REVIEW.json')
def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=['freeze','gate','metrics','review'])
    p.add_argument('--run-dir',default=str(ROOT.parent/'orchestration/deep_run'));p.add_argument('--directory',required=True)
    p.add_argument('--mode',choices=['winner','all'],default='winner');p.add_argument('--minimum-steps',type=int,default=8192)
    a=p.parse_args()
    result=freeze(a.run_dir,a.directory,a.mode,a.minimum_steps) if a.command=='freeze' else globals()[a.command](a.directory)
    print(json.dumps(result,ensure_ascii=False))
if __name__=='__main__':main()
