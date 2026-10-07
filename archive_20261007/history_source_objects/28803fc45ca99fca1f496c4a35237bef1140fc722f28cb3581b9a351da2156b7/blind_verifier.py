"""External-best recovery blind freeze adapter. No training entry point.

draft/gate never open outer truth. freeze requires the exact root-reviewed draft
digest and refuses a stale external best. metrics only reads outer truth after
all immutable blind artifacts and actual same-fold controls have passed gate.
"""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import argparse,hashlib,json,subprocess,sys,time
from pathlib import Path
import numpy as np
from provenance import read,sha,write,require,session_gate,externally_selected,ROOT,RECOVERY,CORE

OLD=ROOT.parent/'bold_search_20261002/column_origin_v32'
MATCHED=ROOT/'baseline_recovery/matched_control'
METRIC_ROOT=ROOT.parent/'aggressive_origin_20261002/joint_kernel_v5/metrics_only'
GRAPH='R_abs0_bypass0'
PYTHON=Path('D:/python/python.exe')
def npz(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def score(y,p):
    require(y.shape==p.shape and y.shape[1]==2 and np.isfinite(p).all() and (p>0).all(),'Metric shape and positive prediction')
    w=np.abs(y-p).sum(0)/np.abs(y).sum(0)
    return dict(wmape_iron=float(w[0]),wmape_time=float(w[1]),score=float(100-50*w.sum()),iron_score=float(100*(1-w[0])),time_score=float(100*(1-w[1])))
def blind_data_gate(path,digest):
    require(sha(path)==digest,'Actual lawful blind packet hash')
    d=npz(path);require(set(d)=={'fit_x','fit_y','fit_ids','query_x','query_ids'},'Physical five-key blind refit packet')
    require(not(set(d['fit_ids'])&set(d['query_ids'])),'FIT/query actual identities excluded')
    require(d['fit_x'].shape==(len(d['fit_ids']),24) and d['query_x'].shape==(len(d['query_ids']),24),'Time legal teacher slot shape')
    require(np.isfinite(d['query_x']).all() and np.isfinite(d['fit_x']).all(),'Actual lawful feature/parent values')
    return d
def control_record(fold,kind,path,inner_ref):
    p=Path(path);r=read(p);phase=p.parents[2];s=read(phase/'SESSION.json');inner=read(inner_ref['result'])
    require(r['stage']=='outer' and r['fold']==fold and inner['stage']=='inner' and inner['fold']==fold,'Actual same-fold control stages')
    sources=r.get('source_hashes',r.get('sources'))
    require(sources==s['sources'] and sources==inner.get('source_hashes',inner.get('sources')),'Actual same-recipe control source lineage')
    for name,h in sources.items():require(sha(Path(s['snapshot'])/name)==h,'Historical actual frozen source '+name)
    if kind=='C063':
        jobpath=phase/'jobs'/('dev'+fold.removeprefix('dev')+'_C063_seed261001_outer.json');job=read(jobpath)
        require(sha(jobpath)==r['job_sha256'],'Actual C063 launch packet')
        require(r['selected_settings']==inner['selected_settings'] and r['selected_iterations']==inner['selected_iterations'],'Actual own-inner frozen C063 recipe')
        require(r['same_FIT_warm_member_index']==inner['same_FIT_warm_member_index']==6 and r['member_seed']==inner['member_seed']==260975,'Same-FIT historical warm source')
        data=job['context'];data_hash=job['context_sha256'];model=p.parent/'model.joblib';model_hash=r['model_sha256']
    else:
        require(r['config']==inner['config'] and r['steps']==inner['steps'],'Actual own-inner frozen forest/T2 recipe')
        data=s['plans'][fold]['outer'];data_hash=s['plans'][fold]['outer_sha256'];model=p.parent/'model.pkl';model_hash=r['model_sha256']
        require(r['data_sha256']==data_hash,'Historical lawful outer data binding');jobpath=None
    require(sha(data)==data_hash and sha(model)==model_hash and sha(p.parent/'prediction.npz')==r['prediction_sha256'] and sha(p.parent/'CURVES.json')==r['curves_sha256'],'Actual historical output/data hashes')
    require(sha(inner_ref['result'])==inner_ref['result_sha256'] and sha(inner_ref['prediction'])==inner_ref['prediction_sha256'],'Actual own-inner reference unchanged')
    return dict(fold=fold,kind=kind,result=str(p.resolve()),result_sha256=sha(p),prediction=str(p.parent/'prediction.npz'),prediction_sha256=r['prediction_sha256'],
        model=str(model),model_sha256=model_hash,curves=str(p.parent/'CURVES.json'),curves_sha256=r['curves_sha256'],
        data=str(data),data_sha256=data_hash,sources=sources,session=str(phase/'SESSION.json'),session_sha256=sha(phase/'SESSION.json'),
        inner_ref=inner_ref,job_packet=str(jobpath) if jobpath else None,job_packet_sha256=sha(jobpath) if jobpath else None)
def control_gate(c,blind):
    require(sha(c['session'])==c['session_sha256'],'Frozen historical SESSION');hs=read(c['session']);r=read(c['result'])
    require(sha(c['result'])==c['result_sha256'] and r['stage']=='outer' and r['fold']==c['fold'],'Actual outer control identity')
    require(r.get('source_hashes',r.get('sources'))==c['sources']==hs['sources'],'Historical source binding')
    for name,h in c['sources'].items():require(sha(Path(hs['snapshot'])/name)==h,'Historical source changed')
    for name in ('prediction','model','curves','data'):require(sha(c[name])==c[name+'_sha256'],'Historical artifact changed '+name)
    d=npz(c['data']);p=npz(c['prediction'])
    require('query_y' not in d and 'selection_y' not in d and np.array_equal(d['fit_ids'],blind['fit_ids']) and np.array_equal(d['query_ids'],blind['query_ids']),'Historical same actual FIT/query roles')
    require(np.array_equal(p['query_ids'],blind['query_ids']) and p['prediction'].shape==(len(blind['query_ids']),2),'Historical same actual prediction IDs')
    require(not(set(d['fit_ids'])&set(d['query_ids'])),'Historical FIT/query excluded')
    if c['kind']=='T2':require(np.array_equal(p['prediction'],blind['query_x'][:,22:24]),'Actual T2 exact blind parent')
    if c['job_packet']:require(sha(c['job_packet'])==c['job_packet_sha256'],'Historical C063 packet unchanged')
    ir=c['inner_ref'];require(sha(ir['result'])==ir['result_sha256'] and sha(ir['prediction'])==ir['prediction_sha256'],'Actual historical own-inner reference')
    return p['prediction']
def selected_draft():
    s=session_gate();state=read(RECOVERY/'STATE.json');cs=read(CORE/'SESSION.json');prior=read(OLD/'OUTER_FREEZE.json')
    selected=[];controls=[];metric_hashes={};plans={};config=None
    for fold in ('dev0','dev1','dev2'):
        rows=[r for r in state['jobs'].values() if r['base_job']['fold']==fold and r['base_job']['config']['id']==GRAPH]
        require(len(rows)==1,'Uniform residual/no-bypass actual family per fold');row=rows[0]
        chosen=externally_selected(row,s,for_export=True);r=chosen['result'];m=chosen['metric']
        require(not r['config']['query_bypass'] and r['config']['support_residual'],'Declared uniform causal graph')
        config=config or r['config'];require(r['config']==config,'Exactly one uniform graph across folds')
        selected.append(dict(fold=fold,config=r['config'],steps=r['completed_steps'],minimum_family_observation=row['completed_steps'],
            family_status_at_draft=row['status'],source_result=chosen['result_path'],source_result_sha256=chosen['result_sha256'],
            job_packet=chosen['job_path'],job_packet_sha256=chosen['job_sha256'],external_metric=chosen['metric_path'],external_metric_sha256=chosen['metric_sha256'],
            own_inner_metrics=m['metrics'],actual_same_fold_control_deltas={c['kind']:c['candidate_combined_delta'] for c in m['matched_actual_controls']},
            strong_control_kind=m['strongest_registered_own_inner_control']['kind'],external_budget_fixed=True))
        p=cs['plans'][fold];blind=blind_data_gate(p['outer'],p['outer_sha256']);plans[fold]=dict(outer=p['outer'],outer_sha256=p['outer_sha256'])
        refs=s['historical_source_refs'][fold]
        controls.append(control_record(fold,'T2',OLD/'results'/('outer_T_actual_T2_'+fold)/'RESULT.json',refs['T2']))
        old_choice=next(c for c in prior['selected'] if c['fold']==fold and c['role']=='previous_winner')
        historical_kind={'T_actual_T2':'T2','T_magnitude_time':'forest_time','T_magnitude_dual':'forest_dual'}[old_choice['config']['id']]
        if historical_kind!='T2':controls.append(control_record(fold,historical_kind,OLD/'results'/('outer_'+old_choice['config']['id']+'_'+fold)/'RESULT.json',refs[historical_kind]))
        controls.append(control_record(fold,'C063',MATCHED/'artifacts'/('dev'+fold.removeprefix('dev')+'_C063_seed261001_outer')/'RESULT.json',refs['C063']))
        available=[c for c in controls if c['fold']==fold]
        require(m['strongest_registered_own_inner_control']['kind'] in {c['kind'] for c in available},'Actual strong own-inner control has matched outer source')
        for c in available:control_gate(c,blind)
        metric_hashes[fold]=sha(METRIC_ROOT/(fold+'.npz'))
        require(metric_hashes[fold]==read(OLD/'SESSION.json')['metrics_only_sha256'][fold],'Existing outer metric-only source hash')
    return dict(status='ROOT_REVIEW_DRAFT_NO_OUTER_JOBS',created_epoch=time.time(),graph=GRAPH,selected=selected,controls=controls,plans=plans,
        worker_session=str(RECOVERY/'SESSION.json'),worker_session_sha256=sha(RECOVERY/'SESSION.json'),worker_sources=s['sources'],seed=s['seed'],
        adapter_source=str(Path(__file__).resolve()),adapter_source_sha256=sha(__file__),
        provenance_source=str(Path(__file__).parent/'provenance.py'),provenance_source_sha256=sha(Path(__file__).parent/'provenance.py'),
        outer_metric_only_hashes=metric_hashes,source_STATE_capture_sha256=sha(RECOVERY/'STATE.json'),
        family_observed_at_least8192=True,selected_point_may_be_earlier_than8192=True,
        query_truth_opened=False,outer_jobs_created=False,new_training_started=False,official_score=None,
        development_folds_reused=True,source_bound_own_inner_selection_only=True)
def draft(path):
    d=selected_draft();write(path,d);return dict(status=d['status'],draft=str(path),draft_sha256=sha(path),selected=[dict(fold=r['fold'],steps=r['steps'],observed=r['minimum_family_observation'],score=r['own_inner_metrics']['score']) for r in d['selected']],controls=len(d['controls']))
def build_jobs(d,dest):
    jobs=[];dest=Path(dest)
    for r in d['selected']:
        fold=r['fold'];plan=d['plans'][fold];jid='outer_'+GRAPH+'_'+fold
        j=dict(id=jid,job_id=jid,fold=fold,stage='outer',config=r['config'],target_steps=r['steps'],parent_checkpoint=None,
            seed=d['seed'],resource_threads=1,sources=d['worker_sources'],snapshot=read(d['worker_session'])['snapshot'],data=plan['outer'],data_sha256=plan['outer_sha256'],out=str(dest/'results'/jid))
        require(not any('truth' in k or 'selection' in k for k in j),'New outer worker packet physically blind')
        jobs.append(j)
    return jobs
def freeze(path,directory,approved_digest):
    require(approved_digest and sha(path)==approved_digest,'Exact root-reviewed draft digest is required')
    d=read(path);require(d['status']=='ROOT_REVIEW_DRAFT_NO_OUTER_JOBS','Only reviewed proposal draft can be frozen')
    require(sha(__file__)==d['adapter_source_sha256'] and sha(d['provenance_source'])==d['provenance_source_sha256'],'Source changed after reviewed draft')
    current=selected_draft()
    for old,new in zip(d['selected'],current['selected']):
        require(old['fold']==new['fold'] and old['source_result_sha256']==new['source_result_sha256'] and old['external_metric_sha256']==new['external_metric_sha256'] and old['config']==new['config'] and old['steps']==new['steps'],'External best changed: root must review a refreshed draft')
    dest=Path(directory);require(not dest.exists(),'Do not overwrite a blind freeze directory');jobs=build_jobs(d,dest)
    f=dict(d);f.update(status='FROZEN_BLIND_REFIT_PREPARED_NOT_STARTED',reviewed_draft=str(Path(path).resolve()),reviewed_draft_sha256=approved_digest,
        jobs=jobs,graph_and_external_steps_frozen_before_truth=True,outer_reward_forbidden=True,official_reward_forbidden=True,training_started=False)
    # Only this explicitly root-authorized command creates jobs. It never runs them.
    dest.mkdir(parents=True)
    for j in jobs:write(dest/'jobs'/(j['id']+'.json'),j)
    write(dest/'OUTER_FREEZE.json',f);write(dest/'PREPARED_OUTER_JOBS.json',dict(jobs=jobs,training_started=False))
    return dict(status=f['status'],jobs=len(jobs),freeze=str(dest/'OUTER_FREEZE.json'))
def worker_receipt_gate(r,j):
    require(r['stage']=='outer' and r['fold']==j['fold'] and r['sources']==j['sources'] and r['config']==j['config'],'Actual frozen blind source/graph')
    require(r['data_sha256']==j['data_sha256'] and r['steps']==r['completed_steps']==r['target_steps']==j['target_steps'],'Externally frozen absolute checkpoint budget')
    require(r['worker_query_truth_physically_absent'] and not r['query_labels_in_optimizer'] and r['external_checkpoint_selection'],'Physical blind worker query-label boundary')
    require('metrics' not in r and 'inner_score' not in r and r['save_load_exact'] and r['old_Iron_exact'] and r['CPU_only'] and r['network_blocked'] and not r['official_score_used'],'Blind unscored saved inference engineering flags')
def gate(directory):
    directory=Path(directory);f=read(directory/'OUTER_FREEZE.json')
    require(sha(__file__)==f['adapter_source_sha256'] and sha(f['provenance_source'])==f['provenance_source_sha256'],'Executing adapter/provenance source bound')
    require(sha(f['worker_session'])==f['worker_session_sha256'],'Frozen worker SESSION');s=session_gate(read(f['worker_session']))
    require(sha(f['reviewed_draft'])==f['reviewed_draft_sha256'],'Reviewed draft changed')
    reviewed=read(f['reviewed_draft'])
    for key in ('selected','controls','plans','seed','worker_sources','worker_session','worker_session_sha256','outer_metric_only_hashes'):
        require(f[key]==reviewed[key],'Frozen protocol differs from reviewed draft '+key)
    require(f['jobs']==build_jobs(reviewed,directory),'Outer jobs exactly reflect reviewed source/graph/budgets')
    for selected in f['selected']:
        require(sha(selected['source_result'])==selected['source_result_sha256'] and sha(selected['external_metric'])==selected['external_metric_sha256'] and sha(selected['job_packet'])==selected['job_packet_sha256'],'Frozen external own-inner selection source')
    checked=[]
    for j in f['jobs']:
        jp=directory/'jobs'/(j['id']+'.json');require(read(jp)==j,'Frozen outer worker packet')
        require(j['sources']==s['sources'] and j['parent_checkpoint'] is None,'Fresh lawful outer initialization, no inner weights')
        d=blind_data_gate(j['data'],j['data_sha256']);out=Path(j['out']);r=read(out/'RESULT.json');worker_receipt_gate(r,j)
        for name,key in [('model.pkl','model_sha256'),('checkpoint.pkl','checkpoint_sha256'),('prediction.npz','prediction_sha256'),('CURVES.json','curves_sha256'),('STAGES.json','stage_events_sha256')]:require(sha(out/name)==r[key],'Blind output hash '+name)
        p=npz(out/'prediction.npz');require(np.array_equal(p['query_ids'],d['query_ids']) and p['prediction'].shape==(len(d['query_ids']),2) and np.isfinite(p['prediction']).all() and (p['prediction']>0).all(),'Blind prediction values/IDs')
        require(np.array_equal(p['prediction'][:,0],d['query_x'][:,22]),'Old Iron exact')
        curves=read(out/'CURVES.json');events=read(out/'STAGES.json')
        require(curves[-1]['step']==j['target_steps'] and all('selection' not in c for c in curves) and [e['step'] for e in events]==list(range(1,j['target_steps']+1)),'Complete FIT-only blind training trajectory')
        for c in f['controls']:
            if c['fold']==j['fold']:control_gate(c,d)
        checked.append(dict(id=j['id'],RESULT_sha256=sha(out/'RESULT.json'),job_packet_sha256=sha(jp),prediction_sha256=r['prediction_sha256']))
    record=dict(passed=True,all_actual_same_fold_control_hashes_and_roles=True,all_blind_artifacts_hashes=True,
        external_graph_and_steps_frozen=True,query_truth_not_opened=True,outer_freeze_sha256=sha(directory/'OUTER_FREEZE.json'),checked=checked)
    write(directory/'PRE_METRIC_GATE.json',record);return record
def metrics(directory):
    directory=Path(directory);before=read(directory/'PRE_METRIC_GATE.json')
    require(before['passed'] and before['query_truth_not_opened'],'Blind hash/source/control gate must precede truth')
    f=read(directory/'OUTER_FREEZE.json');require(before['outer_freeze_sha256']==sha(directory/'OUTER_FREEZE.json'),'Frozen external selection changed');gate(directory)
    rows=[]
    for j in f['jobs']:
        fold=j['fold'];tp=METRIC_ROOT/(fold+'.npz');require(sha(tp)==f['outer_metric_only_hashes'][fold],'Frozen metric-only source hash')
        truth=npz(tp);pred=npz(Path(j['out'])/'prediction.npz');blind=blind_data_gate(j['data'],j['data_sha256'])
        require(np.array_equal(truth['ids'],pred['query_ids']) and np.array_equal(truth['parent'],blind['query_x'][:,22:24]),'Metric source actual query IDs and legal T2 parent')
        m=score(truth['y'],pred['prediction']);comparisons=[]
        for c in f['controls']:
            if c['fold']!=fold:continue
            cp=npz(c['prediction']);cm=score(truth['y'],cp['prediction'])
            comparisons.append(dict(kind=c['kind'],metrics=cm,candidate_combined_delta=m['score']-cm['score'],actual_source_RESULT_sha256=c['result_sha256']))
        selected=next(r for r in f['selected'] if r['fold']==fold);strong=next(c for c in comparisons if c['kind']==selected['strong_control_kind'])
        rows.append(dict(fold=fold,id=j['id'],config=j['config'],steps=j['target_steps'],metrics=m,matched_actual_controls=comparisons,
            strongest_control_kind_frozen_from_own_inner=strong['kind'],delta_vs_actual_own_inner_strong=strong['candidate_combined_delta'],outer_cannot_reselect_graph_steps_or_mix=True))
    review=dict(status='UNIFORM_RECOVERY_MATCHED_BLIND_DIAGNOSTIC_COMPLETE',rows=rows,independent_metric_process=os.getpid(),
        outer_truth_not_used_for_training_or_selection=True,outer_feedback_to_controller=False,official_score=None,
        development_folds_reused=True,original_confirmation_used=False,source_gate_sha256=sha(directory/'PRE_METRIC_GATE.json'),
        claim_scope='Source-bound matched blind confirmation; reused development evidence is not an official score or noise floor.')
    write(directory/'OUTER_REVIEW.json',review);return review
def review(directory):
    gate(directory)
    p=subprocess.run([str(PYTHON),'-X','utf8','-B',str(Path(__file__)),'metrics','--directory',str(directory)],capture_output=True,text=True,encoding='utf-8',
        timeout=180,creationflags=subprocess.CREATE_NO_WINDOW|subprocess.BELOW_NORMAL_PRIORITY_CLASS)
    require(p.returncode==0,'Independent outer metric process failed '+p.stderr[-3000:]);return read(Path(directory)/'OUTER_REVIEW.json')
def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=['draft','freeze','gate','metrics','review']);p.add_argument('--draft',default=str(Path(__file__).parent/'SELECTED_DRAFT.json'));p.add_argument('--approved-draft-sha256');p.add_argument('--directory');a=p.parse_args()
    if a.command=='draft':result=draft(a.draft)
    elif a.command=='freeze':result=freeze(a.draft,a.directory,a.approved_draft_sha256)
    else:require(a.directory,'Directory required');result=globals()[a.command](a.directory)
    print(json.dumps(result,ensure_ascii=False))
if __name__=='__main__':main()
