"""Final external-metric protocol gate, reusing the completed zero-update worker.

The worker's original source/job/RESULT bindings stay intact. Current engine
source is recorded separately. No model process, optimizer or refit is started.
"""
from pathlib import Path
import copy,hashlib,json,time
import numpy as np
import controller,external_metric,prepare

ROOT=Path(__file__).resolve().parent
NAMES=['common.py','column_runtime.py','deep_model.py','recovery_model.py','association_model.py','worker.py',
       'resource_gate.py','policy.py','controller.py','external_metric.py','prepare.py']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def require(x,m):
    if not x:raise ValueError(m)
def save(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def rejected(packet,reason):
    try:external_metric.run(packet)
    except ValueError as e:require(reason in str(e),'Explicit fail-closed reason '+str(e))
    else:raise ValueError('Invalid protocol accepted '+reason)

def run():
    started=time.time();g=ROOT/'controller_gates_correct_branch';jp=g/'jobs/actual_zero.json'
    job=read(jp);out=Path(job['out']);result=read(out/'RESULT.json');snapshot=g/'original_zero_worker_snapshot'
    current={n:sha(ROOT/n) for n in NAMES}
    for name,h in job['sources'].items():require(sha(snapshot/name)==h,'Retained actual original zero-worker source '+name)
    for name in NAMES[:8]:require(current[name]==job['sources'][name],'Tested actual model/worker/policy unchanged '+name)
    require(result['sources']==job['sources'] and result['completed_steps']==job['target_steps']==0
            and read(out/'STAGES.json')==[],'Actual existing zero-update worker identity')
    hashes={n:sha(out/n) for n in ('RESULT.json','model.pkl','checkpoint.pkl','prediction.npz','CURVES.json','STAGES.json')}
    grammar=read(ROOT/'GRAMMAR.json')
    require(len(grammar['new_configs'])==1 and grammar['new_configs'][0]['association_risk']=='margin_association',
            'Only three new margin chains, ordinary controls not queued')
    ordinary=prepare.actual_ordinary_checkpoints(grammar['control_refs'])
    require([ordinary[f]['observed_max_steps'] for f in ('dev0','dev1','dev2')]==[10240,24576,32768],
            'Actual historical observed caps')
    require(all(max(map(int,v['checkpoints']))==v['observed_max_steps'] for v in ordinary.values()),
            'No unobserved ordinary rung scores created')
    truth=g/'own_inner_metric.npz';z=np.load(truth,allow_pickle=False);blind=np.load(job['data'],allow_pickle=False)
    require(set(blind.files)=={'fit_x','fit_y','fit_ids','query_x','query_ids'} and sha(job['data'])==job['data_sha256'],
            'Original physically blind worker packet')
    require(np.array_equal(z['query_ids'],blind['query_ids']),'Actual query IDs')
    session=dict(snapshot=str(ROOT),sources=job['sources'],historical_source_refs=grammar['historical'],
                 ordinary_actual_checkpoints=ordinary,plans={'dev0':dict(metric_truth=str(truth),metric_truth_sha256=sha(truth))})
    row=dict(completed_steps=-1,new_points=0,feedback=[],seconds_per_step=.12,best_metrics=None)
    controller.ingest(g,session,row,jp,out)
    require(row['best_steps']==0 and row['best_source_result']==str(out/'RESULT.json'),'Best selection references actual completed latest source')
    actual=external_metric.metric(z['y'],blind['query_x'][:,22:24]);m=read(out/'INNER_METRIC.json')
    require(m['metrics']==actual and m['ordinary_matched_checkpoint']['available']
            and m['ordinary_matched_checkpoint']['candidate_combined_delta']==0.,'Canonical actual score and matched ordinary0 exact')
    packet=g/'final_engine_metric_protocol.json'
    def packet_for(truth_path=truth,job_path=jp):
        save(packet,dict(scope='own_inner_only_external_metric',job=str(job_path),truth=str(truth_path),
                         truth_sha256=sha(truth_path),controls=grammar['historical']['dev0'],ordinary_checkpoints=ordinary['dev0']))
    changed=g/'final_changed_metric_labels.npz';np.savez_compressed(changed,y=z['y']*1.1,query_ids=z['query_ids'])
    packet_for(changed);external_metric.run(packet)
    require(read(out/'INNER_METRIC.json')['metrics']!=actual,'Only external metric process sees query labels')
    require(all(sha(out/n)==h for n,h in hashes.items()),'Metric labels cannot change any worker artifact')
    wrong_ids=g/'final_wrong_metric_IDs.npz';np.savez_compressed(wrong_ids,y=z['y'],query_ids=z['query_ids'][::-1])
    packet_for(wrong_ids);rejected(packet,'IDs')
    badjob=copy.deepcopy(job);badjob['selection']='forbidden';badjp=g/'final_bad_job.json';save(badjp,badjob)
    packet_for(job_path=badjp);rejected(packet,'label-blind')
    packet_for()
    try:
        diagnostic=copy.deepcopy(result);diagnostic['wrong_FIT_MAE']=1e9;diagnostic['association_hinge']=0.
        save(out/'RESULT.json',diagnostic);external_metric.run(packet)
        require(read(out/'INNER_METRIC.json')['metrics']==actual,'Wrong error and hinge cannot earn a score')
        wrong=copy.deepcopy(result);wrong['selection_prediction_branch']='deranged_support';save(out/'RESULT.json',wrong)
        rejected(packet,'correct support branch')
    finally:save(out/'RESULT.json',result)
    external_metric.run(packet)
    require(all(sha(out/n)==h for n,h in hashes.items()),'All original actual worker bytes restored and unchanged')
    checks=prepare.math_gate()+[
        'preserved_actual_zero_worker_original_sources_all_artifacts_no_optimizer_or_repeat',
        'current_engine_separately_bound_unchanged_model_worker_policy',
        'correct_branch_external_canonical_T2_score_exact',
        'source_selected_is_actual_completed_latest_checkpoint',
        'metric_label_change_never_changes_worker_or_model',
        'wrong_IDs_and_query_bearing_metadata_failclosed',
        'wrong_error_or_hinge_cannot_earn_primary_reward',
        'wrong_support_prediction_branch_failclosed',
        'four_actual_T2_forests_C063_sources_and_ID_gates',
        'real_ordinary_same_checkpoint_source_and_unequal_observed_caps_no_future_scores']
    receipt=dict(passed=True,checks=checks,model_optimizer_updates=0,research_jobs_launched=0,
        new_model_worker_processes_launched=0,sources=current,zero_worker_actual_sources=job['sources'],
        zero_worker_source_evidence=str(snapshot),zero_worker_actual_risk_role=job['config']['association_risk'],
        zero_worker_actual_RESULT_sha256=hashes['RESULT.json'],actual_control_worker_completed_steps=0,
        existing_completed_zero_worker_reused=True,completed_worker_retrained=False,
        current_engine_protocol_tested_on_preserved_original_source_zero_worker=True,
        ordinary_chains_retrained=False,ordinary_control_observed_caps=[10240,24576,32768],
        external_metric_and_model_labels_physically_separate=True,controller_test_source_sha256=sha(__file__),
        elapsed_seconds=time.time()-started)
    save(ROOT/'CONTROLLER_TESTS.json',receipt)
    print(json.dumps(dict(passed=True,checks=len(checks),optimizer_updates=0,new_worker_processes=0,source_rebinding_fabricated=False)))

if __name__=='__main__':run()
