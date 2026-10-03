"""Root-only finite cold-role preparation; never launch here."""
from pathlib import Path
import argparse,hashlib,importlib.util,json,shutil
import numpy as np
ROOT=Path(__file__).resolve().parent
SOURCES=('model.py','canonical_adapter.py','adapter.py','common.py','resource_gate.py','worker.py','controller.py','external_metric.py','policy.py','inherited_policy.py','prepare.py','protocol_test.py','INHERITED_HISTORY_POLICY_SELECTION.json')
def read(p):return json.loads(Path(p).read_text('utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def require(v,m):
    if not v:raise ValueError(m)
def source_manifest():return {n:sha(ROOT/n) for n in SOURCES}
def model_gate(path):
    g=read(path);require(g.get('passed') is True,'Necessary cold-role gate '+str(path))
    for n,h in g['source_hashes'].items():require(sha(ROOT/n)==h,'Current cold-role source gate '+n)
    require(not g.get('query_labels_read',False),'No query labels in model gate');return g
def validate_gates():
    p=read(ROOT/'PROPOSAL.json');model_gate(ROOT/'MODEL_TESTS.json');cost=model_gate(ROOT/'ACTUAL_FIT_GATE.json');g=read(ROOT/'PROTOCOL_TESTS.json')
    require(g['passed'] and g['source_hashes']==source_manifest() and g['actual_research_optimizer_updates']==0 and not g['actual_query_truth_opened'] and not g['official_FIT_opened'],'Necessary synthetic protocol bound to final source')
    inherited=read(ROOT/'INHERITED_HISTORY_POLICY_SELECTION.json')
    require(inherited['history_metric_input_count']==99 and inherited['selected_rule']=='conditional_checkpoint' and not inherited['unknown_outcomes_fabricated'],'Actual inherited finite history selection')
    require(sha(ROOT/'INHERITED_HISTORY_POLICY_SELECTION.json')==p['history_selection_sha256'],'Inherited source lineage')
    require(not p['source_frozen'] and not p['actual_long_chain_started'],'Preparation only original declaration')
    return p,cost
def metric_module():
    spec=importlib.util.spec_from_file_location('explicit_new_crossfit_metric',ROOT/'external_metric.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    require(Path(m.__file__).resolve()==ROOT/'external_metric.py','No shadowed external metric');return m
def actual_metadata_gate(p):
    metric=metric_module();controls={};packets={}
    for fold,d in p['blind_data_refs'].items():
        require(sha(d['path'])==d['sha256'],'Lawful five-key data bytes')
        with np.load(d['path'],allow_pickle=False) as z:
            require(set(z.files)=={'fit_x','fit_y','fit_ids','query_x','query_ids'},'Physical query-truth absent packet')
            require(not(set(z['fit_ids'])&set(z['query_ids'])) and len(z['fit_ids'])>=256,'Logical outer query excluded from FIT roles')
            require(np.isnan(z['fit_x'][:,23]).all() and np.isnan(z['query_x'][:,23]).all(),'Independent rawTime no parent')
            ids=z['query_ids'].copy()
        controls[fold]=p['controls'][fold];metric.validate_controls(controls[fold],fold,ids);packets[fold]=d
        tr=p['metric_truth_refs'][fold];require(sha(tr['path'])==tr['sha256'],'Metric-only truth byte identity, values unopened')
    return controls,packets
def prepare():
    p,cost=validate_gates();require(not any((ROOT/n).exists() for n in ('SESSION.json','snapshot','STATE.json','DRIVER.json','COMPLETED.json')),'Root single independent freeze only')
    from adapter import configs
    from resource_gate import DEFAULT_STATES
    cfgs=configs();require(len(cfgs)==1 and cfgs[0]['origin']=='absolute_time','One declared cold-role structural transfer')
    controls,packets=actual_metadata_gate(p);selection=dict(read(ROOT/'INHERITED_HISTORY_POLICY_SELECTION.json'))
    selection.update(minimum_observation_steps=2048,maximum_steps=8192,inherited_history_selection_sha256=sha(ROOT/'INHERITED_HISTORY_POLICY_SELECTION.json'),inherited_policy_source_sha256=selection['policy_source_sha256'],policy_source_sha256=sha(ROOT/'policy.py'),old_replay_selects_rule_only=True,new_cold_role_outcome_prior_used=False,observation2048_not_training_sufficiency=True,actual_FIT_gate_sha256=sha(ROOT/'ACTUAL_FIT_GATE.json'),administrative_cap_not_learning_stop=True)
    save(ROOT/'CROSSFIT_POLICY_SELECTION.json',selection);snap=ROOT/'snapshot';snap.mkdir()
    for n in SOURCES:shutil.copyfile(ROOT/n,snap/n)
    shutil.copyfile(ROOT/'CROSSFIT_POLICY_SELECTION.json',snap/'CROSSFIT_POLICY_SELECTION.json');sources=source_manifest();sources['CROSSFIT_POLICY_SELECTION.json']=sha(snap/'CROSSFIT_POLICY_SELECTION.json')
    require(all(sha(snap/n)==h for n,h in sources.items()),'Final snapshot bytes exact')
    rows={};plans={};rungs=[0,256,1024,2048,4096,8192]
    for fold,d in packets.items():
        data=ROOT/'blind_data'/(fold+'.npz');data.parent.mkdir(exist_ok=True);shutil.copyfile(d['path'],data);tr=p['metric_truth_refs'][fold]
        plans[fold]=dict(metric_truth=tr['path'],metric_truth_sha256=tr['sha256'],origin_packets={'absolute_time':dict(path=str(data),sha256=sha(data))})
        cfg=cfgs[0];jid='pair_'+fold;job=dict(id=jid,fold=fold,stage='inner',config=cfg,seed=p['seed'],data=str(data),data_sha256=sha(data),snapshot=str(snap),sources=sources,encoder_budget=8192)
        rows[jid]=dict(id=jid,status='ready',base_job=job,rungs=rungs,completed_steps=-1,per_encoder_steps=-1,total_encoder_optimizer_updates=0,feedback=[],new_points=0,best_metrics=None,created_order=len(rows),seconds_per_step=cost.get('conservative_seconds_per_logical_update',1.))
    states=list(dict.fromkeys([str(q) for q in DEFAULT_STATES]+[str(ROOT.parent/'rank_geometry_recovery_v1'/'LIVE.json'),str(ROOT.parent/'warm_support_risk_v1'/'LIVE.json'),str(ROOT/'LIVE.json')]))
    session=dict(schema='crossfit_geometry_transfer_finite_v1',run_dir=str(ROOT),snapshot=str(snap),sources=sources,plans=plans,historical_source_refs=controls,policy_selection=selection,policy_selection_sha256=sha(snap/'CROSSFIT_POLICY_SELECTION.json'),max_workers=3,global_task_limit=14,start_below_cpu_percent=92.,minimum_free_gb=3.,resource_states=states,deadline_iso='2026-10-03T03:00:00+00:00',encoder_cap=8192,total_new_encoder_updates_cap=49152,minimum_observation_steps=2048,PROPOSAL_sha256=sha(ROOT/'PROPOSAL.json'),query_truth_worker_absent=True,self_only_control=True,primary_fixed_disjoint_role_swap_average=True,full_DreamRSI_or_RRSI_copy_claimed=False)
    save(ROOT/'SESSION.json',session);save(ROOT/'STATE.json',dict(jobs=rows,events=[],completed_segments=0,feedback_model=None));save(ROOT/'READY.json',dict(passed=True,SESSION_sha256=sha(ROOT/'SESSION.json'),sources=sources,new_logical_chains=3,new_cold_encoders=6,actual_long_training_started=False,query_truth_opened=False));return session
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('action',choices=['check','prepare']);v=a.parse_args()
    if v.action=='check':validate_gates();print('Crossfit role sources/gates ready, not frozen')
    else:prepare();print('Three logical cold-role pairs queued, not launched')
