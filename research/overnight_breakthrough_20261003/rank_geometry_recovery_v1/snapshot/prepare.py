"""Freeze 18 new independent geometry chains; preparation never starts them."""
from pathlib import Path
import argparse,hashlib,json,os,shutil
import numpy as np
ROOT=Path(__file__).resolve().parent
TASK=ROOT.parent
OLD=TASK/'context_association_risk_v1'
SOURCE_NAMES=['model.py','adapter.py','common.py','worker.py','resource_gate.py','policy.py','history_replay.py','controller.py','external_metric.py','prepare.py','HISTORY_POLICY_SELECTION.json']
PYTHON=r'D:\python\python.exe'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.prepare.partial');t.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8');os.replace(t,p)
def require(x,m):
    if not x:raise ValueError(m)
def validate_gates():
    math=read(ROOT/'TESTS.json');require(math['passed'] and len(math['math_checks'])==15 and sha(ROOT/'model.py')==math['model_source_sha256'],'Actual mathematical model gates')
    actual=read(ROOT/'engineering_actual_gate/ACTUAL_FIT_GATE.json');amend=read(ROOT/'engineering_actual_gate/METADATA_GATE_AMENDMENT.json')
    require(actual['passed'] and actual['counts']['configs']==18 and actual['no_query_or_outer_truth_opened'] and actual['source_worker_physically_five_key_label_blind_packet'],'Actual 18 necessary FIT two-update/resume checks')
    require(amend['passed'] and amend['original_actual_gate_sha256']==sha(ROOT/'engineering_actual_gate/ACTUAL_FIT_GATE.json') and amend['removal_of_exact_declared_line_reconstructs_old_adapter_bytes'],'Preserved original gate plus declared metadata repair')
    require(amend['optimizer_updates_repeated']==0 and not amend['official_data_reopened'] and not amend['model_risk_episode_seed_learning_rate_or_budget_changed'],'No duplicated actual optimization for metadata')
    for name,h in amend['source_bindings'].items():require(sha(ROOT/name)==h,'Final amended engineering source '+name)
    raw=(ROOT/'adapter.py').read_bytes();line=(amend['inserted_line']+'\n').encode('utf-8')
    require(raw.count(line)==1 and hashlib.sha256(raw.replace(line,b'',1)).hexdigest()==amend['old_adapter_sha256'],'Exact byte-level metadata-only amendment')
    require(actual['sources']['adapter.py']==amend['old_adapter_sha256'] and sha(ROOT/'adapter.py')==amend['new_adapter_sha256'],'Actual old/final source provenance retained')
    policy=read(ROOT/'POLICY_TESTS.json');require(policy['status']=='passed' and policy['tests']==20 and policy['failures']==policy['errors']==0 and policy['model_optimizer_updates']==0,'Finite history/policy tests')
    for name,h in policy['source_hashes'].items():require(sha(ROOT/name)==h,'Tested policy source '+name)
    selection=read(ROOT/'HISTORY_POLICY_SELECTION.json');require(selection['history_metric_input_count']==99 and selection['selected_rule']=='conditional_checkpoint' and selection['terminal_scores_equal_to_static'] and not selection['unknown_outcomes_fabricated'],'Actual history selection and limits')
    require(selection['policy_source_sha256']==sha(ROOT/'policy.py') and selection['history_replay_source_sha256']==sha(ROOT/'history_replay.py') and selection['history_replay_public_sha256']==sha(ROOT/'HISTORY_REPLAY_PUBLIC.json'),'History replay actual source/hash binding')
    resources=read(ROOT/'RESOURCE_TESTS_REUSE.json');require(resources['passed'] and resources['helper_sha256']==sha(ROOT/'resource_gate.py'),'Byte-exact shared helper prior engineering gate')
    old_resource=read(resources['original_receipt']);require(sha(resources['original_receipt'])==resources['original_receipt_sha256'] and old_resource['check_count']==6 and all(x['passed'] for x in old_resource['checks']) and old_resource['helper_sha256']==resources['helper_sha256'],'Six actual shared helper engineering checks')
    engine=read(ROOT/'ENGINE_TESTS.json');require(engine['passed'] and engine['model_optimizer_updates']==0 and engine['checks_count']>=14,'Physical worker/metric/controller protocol gates')
    for name,h in engine['sources'].items():require(sha(ROOT/name)==h,'Final tested engine source '+name)
    return dict(model_gate_sha256=sha(ROOT/'TESTS.json'),actual_gate_sha256=sha(ROOT/'engineering_actual_gate/ACTUAL_FIT_GATE.json'),metadata_amendment_sha256=sha(ROOT/'engineering_actual_gate/METADATA_GATE_AMENDMENT.json'),
        policy_gate_sha256=sha(ROOT/'POLICY_TESTS.json'),shared_resource_gate_sha256=sha(ROOT/'RESOURCE_TESTS_REUSE.json'),engine_gate_sha256=sha(ROOT/'ENGINE_TESTS.json'))
def prepare():
    require(not(ROOT/'SESSION.json').exists() and not(ROOT/'snapshot').exists() and not(ROOT/'DRIVER.json').exists(),'Do not overwrite any existing freeze/run')
    gates=validate_gates()
    from adapter import configs,RUNG_POINTS
    cfgs=configs();require(len(cfgs)==6 and len({c['id'] for c in cfgs})==6 and {c['risk'] for c in cfgs}=={'literal_mae','rnc'} and {c['origin'] for c in cfgs}=={'time','absolute_time','dual'},'Exactly six new graph/risk origins')
    require(all(c['checkpoints']==RUNG_POINTS and c['max_steps']==32768 and c['temperature']==2. for c in cfgs),'Fixed budget/risk geometry')
    require(all(c['label_space']=={'time':'residual_time','absolute_time':'absolute_time','dual':'absolute_dual'}[c['origin']] for c in cfgs),'Truthful target-role metadata')
    old=read(OLD/'SESSION.json')
    for n,h in old['sources'].items():require(sha(Path(old['snapshot'])/n)==h,'Actual lawful source packet lineage '+n)
    require((OLD/'COMPLETED.json').exists() and not(OLD/'FAILED.json').exists(),'Previously completed lawful packet source')
    sibling=TASK/'baseline_recovery/composed_risk_v1/resource_gate.py';require(sha(sibling)==sha(ROOT/'resource_gate.py'),'Every sibling uses same literal start-lock protocol')
    for n in SOURCE_NAMES:
        require((ROOT/n).is_file(),'Complete new source '+n)
        if n.endswith('.py'):compile((ROOT/n).read_text(encoding='utf-8-sig'),str(ROOT/n),'exec')
    snap=ROOT/'snapshot';snap.mkdir()
    for n in SOURCE_NAMES:shutil.copyfile(ROOT/n,snap/n)
    sources={n:sha(snap/n) for n in SOURCE_NAMES};plans={};records={};order=0
    controls=old['historical_source_refs']
    for fold in ('dev0','dev1','dev2'):
        p=old['plans'][fold];require(sha(p['blind_inner'])==p['blind_inner_sha256'] and sha(p['metric_truth'])==p['metric_truth_sha256'],'Lawful actual same-fold packet identity')
        z=np.load(p['blind_inner'],allow_pickle=False);require(set(z.files)=={'fit_x','fit_y','fit_ids','query_x','query_ids'} and not(set(z['fit_ids'])&set(z['query_ids'])),'Only disjoint physical five-key source roles')
        require(np.isfinite(z['fit_x']).all() and np.isfinite(z['query_x']).all(),'Original legal actual teachers finite')
        origin_packets={}
        for origin in ('time','absolute_time','dual'):
            v={k:z[k].copy() for k in z.files}
            if origin=='absolute_time':v['fit_x'][:,23]=np.nan;v['query_x'][:,23]=np.nan
            if origin=='dual':v['fit_x'][:,22:24]=np.nan;v['query_x'][:,22:24]=np.nan
            path=ROOT/'blind_data'/(fold+'_'+origin+'_inner.npz');path.parent.mkdir(exist_ok=True);np.savez_compressed(path,**v)
            origin_packets[origin]=dict(path=str(path),sha256=sha(path),original_legal_packet_sha256=p['blind_inner_sha256'],FIT_role_ID_sha256=hashlib.sha256(v['fit_ids'].tobytes()).hexdigest(),query_ID_sha256=hashlib.sha256(v['query_ids'].tobytes()).hexdigest(),
                parent_Time_physically_absent=origin!='time',all_parent_slots_physically_absent=origin=='dual',same_origin_both_risks_share_packet=True)
        truth=ROOT/'metric_only'/(fold+'_inner.npz');truth.parent.mkdir(exist_ok=True);shutil.copyfile(p['metric_truth'],truth)
        # Preparation copies and hashes labels; it does not load or score them.
        plans[fold]=dict(origin_packets=origin_packets,metric_truth=str(truth),metric_truth_sha256=sha(truth),original_metric_truth_sha256=p['metric_truth_sha256'])
        for name,c in controls[fold].items():
            require(sha(c['result'])==c['result_sha256'] and sha(c['prediction'])==c['prediction_sha256'],'Actual registered control '+name)
            r=read(c['result']);cp=np.load(c['prediction'],allow_pickle=False);require(r['stage']=='inner' and r['fold']==fold and np.array_equal(cp['query_ids'],z['query_ids']),'Actual same-fold matched control '+name)
        for cfg in cfgs:
            jid='inner_'+cfg['id']+'_'+fold;packet=origin_packets[cfg['origin']]
            job=dict(id=jid,job_id=jid,fold=fold,stage='inner',config=cfg,seed=20261003,sources=sources,snapshot=str(snap),data=packet['path'],data_sha256=packet['sha256'],resource_threads=1)
            require(not any('truth' in k or 'selection' in k for k in job),'No query labels/metric path in worker job')
            records[jid]=dict(base_job=job,status='ready',completed_steps=-1,rungs=RUNG_POINTS,seconds_per_step=.12,new_points=0,feedback=[],created_order=order,best_metrics=None);order+=1
    require(len(records)==18,'18 new chains, no recycled optimizer trajectories')
    for fold in ('dev0','dev1','dev2'):
        for origin in ('time','absolute_time','dual'):
            paired=[r['base_job'] for r in records.values() if r['base_job']['fold']==fold and r['base_job']['config']['origin']==origin]
            require(len(paired)==2 and paired[0]['seed']==paired[1]['seed'] and paired[0]['data_sha256']==paired[1]['data_sha256'],'Actual same-init/episode/packet paired risks')
    policy=read(snap/'HISTORY_POLICY_SELECTION.json');selection_sha=sha(snap/'HISTORY_POLICY_SELECTION.json')
    session=dict(schema='literal_geometry_physical_blind_worker_external_metric_v1',snapshot=str(snap),sources=sources,grammar=cfgs,plans=plans,seed=20261003,
        historical_source_refs=controls,historical_same_fold_own_inner_controls=old['historical_same_fold_own_inner_controls'],policy_selection=policy,policy_selection_sha256=selection_sha,
        history_replay_gate_sha256=sha(ROOT/'POLICY_TESTS.json'),history_actual_points=99,actual_feedback_required_for_dispatch=True,
        deadline_iso='2026-10-03T03:00:00+00:00',max_workers=14,global_task_limit=14,minimum_free_gb=3.,start_below_cpu_percent=92.,worker_threads=1,
        resource_states=[str(TASK/'baseline_recovery/composed_risk_v1/LIVE.json'),str(TASK/'representation_recovery_v1/LIVE.json'),str(ROOT/'LIVE.json'),str(TASK/'orchestration/deep_v2_run/LIVE.json'),str(TASK/'orchestration/deep_v2_run/STATE.json')],
        resource_alias=str(TASK/'representation_recovery_v1/LIVE.json'),allowed_alias_path=str(TASK/'representation_recovery_v1/LIVE.json'),previous_alias_owner_phase=str(OLD),
        previous_owner_completed_sha256=sha(OLD/'COMPLETED.json'),previous_owner_driver_sha256=sha(OLD/'DRIVER.json'),alias_claimed_during_prepare=False,
        whole_query_chunk_FIT_diagnostic_exclusion=True,all_lawful_FIT_support_used=True,same_spout_support_filter=False,
        minimum_observation_steps=8192,maximum_steps=32768,maximum_new_segments=324,budget_cap_not_training_sufficiency_proof=True,
        heldout_query_truth_physically_absent_from_worker=True,independent_metric_process_only=True,old_completed_controls_retrained=False,
        same_initial_seed_for_all_risks_origins=True,development_folds_reused=True,related_worlds=True,noise_floor_calibrated=False,
        full_DreamRSI_RRSI_replication=False,outer_reward_forbidden=True,original_confirmation_used=False,official_reward_forbidden=True,unknown_future_scores_not_fabricated=True,engineering_gates=gates)
    write(ROOT/'SESSION.json',session);write(ROOT/'STATE.json',dict(jobs=records,events=[],completed_segments=0,prepared_only=True))
    write(ROOT/'LIVE.json',dict(running={},ready=18,completed_segments=0,prepared_not_started=True,registry_owner=str(ROOT.resolve())))
    ready=dict(status='source_frozen_18_new_geometry_chains_prepared_not_started',snapshot=str(snap),sources=sources,new_chains=18,new_configs=6,policy_selection_sha256=selection_sha,
        shared_limit14=True,single_thread=True,run_command=[PYTHON,'-X','utf8','-B',str(snap/'controller.py'),'run','--run-dir',str(ROOT)],
        snapshot_command=[PYTHON,'-X','utf8','-B',str(snap/'controller.py'),'snapshot','--run-dir',str(ROOT)],
        research_training_started=False,resource_alias_claimed=False,SESSION_sha256=sha(ROOT/'SESSION.json'),engineering_gates=gates)
    write(ROOT/'READY.json',ready);print(json.dumps(ready,ensure_ascii=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','validate-gates']);a=p.parse_args();prepare() if a.action=='prepare' else print(json.dumps(validate_gates(),ensure_ascii=False))
