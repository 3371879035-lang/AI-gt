"""Prepare six paired warm chains only after model, cost and protocol gates."""
from pathlib import Path
import argparse,hashlib,importlib.util,json,shutil,sys
import numpy as np
ROOT=Path(__file__).resolve().parent
PYTHON=r'D:\python\python.exe'
SOURCES=('model.py','adapter.py','common.py','resource_gate.py','worker.py','controller.py','external_metric.py','policy.py','inherited_policy.py','prepare.py','protocol_test.py','INHERITED_HISTORY_POLICY_SELECTION.json')
def read(p):return json.loads(Path(p).read_text('utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def require(v,m):
    if not v:raise ValueError(m)
def source_manifest():return {n:sha(ROOT/n) for n in SOURCES}
def model_gate(path):
    g=read(path);require(g.get('passed') is True,'Necessary warm migration gate '+str(path))
    for n,h in g['source_hashes'].items():require(sha(ROOT/n)==h,'Warm mathematical/source binding '+n)
    require(not g.get('query_labels_read',False) and not g.get('query_truth_opened',False),'No query labels in warm gates');return g
def validate_gates():
    proposal=read(ROOT/'PROPOSAL.json');tests=model_gate(ROOT/'MODEL_TESTS.json');cost=model_gate(ROOT/'ACTUAL_FIT_COST_GATE.json');engineering=read(ROOT/'PROTOCOL_TESTS.json')
    require(engineering['passed'] and engineering['source_hashes']==source_manifest() and engineering['warm_worker_optimizer_updates']==0 and engineering['synthetic_parent_fixture_RNC_updates']==1 and not engineering['official_FIT_opened'] and not engineering['actual_query_truth_opened'],'Necessary synthetic source protocol with explicit fixture versus warm update counts')
    require(not proposal['source_frozen'] and not proposal['actual_long_chain_started'],'Original prepare scope')
    inherited=read(ROOT/'INHERITED_HISTORY_POLICY_SELECTION.json');require(inherited['history_metric_input_count']==99 and inherited['selected_rule']=='conditional_checkpoint' and not inherited['unknown_outcomes_fabricated'],'Measured old history replay bound')
    require(sha(ROOT/'INHERITED_HISTORY_POLICY_SELECTION.json')==proposal['history_selection_sha256'],'Historical policy selection lineage')
    return proposal,tests,cost
def geometry_bindings(g):
    return dict(checkpoint=g['checkpoint'],checkpoint_sha256=g['checkpoint_sha256'],source_result=g['source_result'],source_RESULT_sha256=g['source_RESULT_sha256'],source_snapshot=g['source_snapshot'],sources=g['source_hashes'],base_step=g['encoder_step'],model=g['model'],model_sha256=g['model_sha256'],prediction=g['prediction'],prediction_sha256=g['prediction_sha256'],data_sha256=g['data_sha256'],parameter_sha256=g['parameter_sha256'],preprocessing_sha256=g['preprocessing_sha256'])
def actual_metadata_gate(proposal):
    # Canonical dependencies are local immutable bytes; metric is explicitly this new file.
    from resource_gate import DEFAULT_STATES
    spec=importlib.util.spec_from_file_location('warm_local_metric_protocol',ROOT/'external_metric.py');em=importlib.util.module_from_spec(spec);spec.loader.exec_module(em)
    require(Path(em.__file__).resolve()==ROOT/'external_metric.py','Explicit new external metric module')
    controls={}
    for g in proposal['geometries']:
        for n,h in g['source_hashes'].items():require(sha(Path(g['source_snapshot'])/n)==h,'Actual historical RNC source '+n)
        for k,hk in [('source_result','source_RESULT_sha256'),('model','model_sha256'),('checkpoint','checkpoint_sha256'),('prediction','prediction_sha256'),('data','data_sha256')]:require(sha(g[k])==g[hk],'Actual selected geometry '+k)
        with np.load(g['data'],allow_pickle=False) as z:
            require(set(z.files)=={'fit_x','fit_y','fit_ids','query_x','query_ids'},'Physical five-key packet');ids=z['query_ids'].copy();require(not(set(ids)&set(z['fit_ids'])),'True row roles')
            require(np.isnan(z['query_x'][:,23]).all() and np.isnan(z['fit_x'][:,23]).all(),'Independent raw-Time parent absence')
        refs=proposal['controls'][g['fold']];em.validate_controls(refs,g['fold'],ids);controls[g['fold']]=refs
        tr=proposal['metric_truth_refs'][g['fold']];require(sha(tr['path'])==tr['sha256'],'Metric-only truth bytes; values not opened')
    return controls,[str(p) for p in DEFAULT_STATES]
def prepare(additional_cap=8192,max_workers=6):
    p,t,cost=validate_gates();require(not any((ROOT/n).exists() for n in ('SESSION.json','snapshot','DRIVER.json','STATE.json','COMPLETED.json')),'Only root single independent freeze')
    require(additional_cap in (1024,2048,4096,8192,16384,32768) and 1<=max_workers<=6,'Root cost-bound additional budget and paired worker limits')
    from adapter import configs
    controls,states=actual_metadata_gate(p);cfgs=configs();require(len(cfgs)==2 and {c['id'] for c in cfgs}=={'W_sampled96','W_all_fit_minus_Q32'},'Exactly same-parent support-risk pair')
    inheritance=read(ROOT/'INHERITED_HISTORY_POLICY_SELECTION.json');selection=dict(inheritance)
    selection.update(minimum_observation_steps=1024,maximum_steps=additional_cap,inherited_history_selection_sha256=sha(ROOT/'INHERITED_HISTORY_POLICY_SELECTION.json'),inherited_policy_source_sha256=inheritance['policy_source_sha256'],policy_source_sha256=sha(ROOT/'policy.py'),warm_observation_was_not_chosen_by_old_replay=True,old_replay_selects_rule_only=True,new_warm_arm_outcome_prior_used=False,actual_FIT_cost_gate_sha256=sha(ROOT/'ACTUAL_FIT_COST_GATE.json'),administrative_cap_not_learning_stop=True)
    save(ROOT/'WARM_POLICY_SELECTION.json',selection);snapshot=ROOT/'snapshot';snapshot.mkdir()
    for n in SOURCES:shutil.copyfile(ROOT/n,snapshot/n)
    shutil.copyfile(ROOT/'WARM_POLICY_SELECTION.json',snapshot/'WARM_POLICY_SELECTION.json');sources=source_manifest();sources['WARM_POLICY_SELECTION.json']=sha(snapshot/'WARM_POLICY_SELECTION.json')
    require(all(sha(snapshot/n)==h for n,h in sources.items()),'Copied final snapshot source hashes exact')
    plans={};rows={};rungs=[x for x in (0,64,256,1024,2048,4096,8192,16384,32768) if x<=additional_cap]
    for g in p['geometries']:
        fold=g['fold'];data=ROOT/'blind_data'/(fold+'.npz');data.parent.mkdir(exist_ok=True);shutil.copyfile(g['data'],data);truth=p['metric_truth_refs'][fold]
        plans[fold]=dict(metric_truth=truth['path'],metric_truth_sha256=truth['sha256'],origin_packets={'absolute_time':dict(path=str(data),sha256=sha(data))})
        for cfg in cfgs:
            jid=cfg['id']+'_'+fold;job=dict(id=jid,fold=fold,stage='inner',config=cfg,seed=p['seed'],data=str(data),data_sha256=sha(data),snapshot=str(snapshot),sources=sources,warm_parent=geometry_bindings(g),additional_budget=additional_cap)
            rows[jid]=dict(id=jid,status='ready',base_job=job,rungs=rungs,completed_steps=-1,base_RNC_step=g['encoder_step'],additional_MAE_steps=-1,feedback=[],new_points=0,best_metrics=None,created_order=len(rows),seconds_per_step=cost.get('conservative_seconds_per_update',1.))
    states=list(dict.fromkeys(states+[str(ROOT.parent/'rank_geometry_recovery_v1'/'LIVE.json'),str(ROOT.parent/'frozen_geometry_response_v1'/'LIVE.json'),str(ROOT/'LIVE.json')]))
    session=dict(schema='warm_support_risk_finite_v1',run_dir=str(ROOT),snapshot=str(snapshot),sources=sources,plans=plans,historical_source_refs=controls,policy_selection=selection,policy_selection_sha256=sha(snapshot/'WARM_POLICY_SELECTION.json'),max_workers=max_workers,global_task_limit=14,start_below_cpu_percent=92.,minimum_free_gb=3.,resource_states=states,deadline_iso='2026-10-03T03:00:00+00:00',delivery_freeze_priority_iso='2026-10-03T01:00:00+00:00',additional_cap=additional_cap,cost_gate_sha256=sha(ROOT/'ACTUAL_FIT_COST_GATE.json'),PROPOSAL_sha256=sha(ROOT/'PROPOSAL.json'),query_truth_worker_absent=True,paired_same_AdamW_RNG_parent=True,new_DreamRSI_full_copy_claimed=False)
    save(ROOT/'SESSION.json',session);save(ROOT/'STATE.json',dict(jobs=rows,events=[],completed_segments=0,feedback_model=None));save(ROOT/'READY.json',dict(passed=True,SESSION_sha256=sha(ROOT/'SESSION.json'),sources=sources,new_chains=6,actual_long_training_started=False,query_truth_opened=False));return session
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('action',choices=['check','prepare']);a.add_argument('--additional-cap',type=int,default=8192);a.add_argument('--max-workers',type=int,default=6);v=a.parse_args()
    if v.action=='check':validate_gates();print('Warm sources/gates ready; not frozen')
    else:prepare(v.additional_cap,v.max_workers);print('Six paired warm chains queued; not launched')
