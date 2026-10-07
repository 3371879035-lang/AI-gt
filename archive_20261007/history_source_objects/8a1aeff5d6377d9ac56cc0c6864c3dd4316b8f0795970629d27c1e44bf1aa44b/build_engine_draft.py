"""Relocate the already tested engine into this unstarted supervision study.

This script writes only new draft source. It does not prepare, freeze, fit,
launch a research worker, read outer targets, or change an older snapshot.
"""
from pathlib import Path
import hashlib,json

ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/'representation_recovery_v1/snapshot'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def replace(text,old,new):
    if old not in text:raise ValueError('Missing relocation anchor: '+old[:100])
    return text.replace(old,new)
def put(name,text):
    p=ROOT/name
    if p.exists():raise ValueError('Do not overwrite an existing engine draft '+name)
    p.write_text(text,encoding='utf-8',newline='\n')

def run():
    if (ROOT/'SESSION.json').exists() or (ROOT/'snapshot').exists():raise ValueError('Already frozen')
    policy=(OLD/'policy.py').read_text(encoding='utf-8-sig')
    put('policy.py',policy)
    controller=(OLD/'controller.py').read_text(encoding='utf-8-sig')
    controller=replace(controller,'Finite nine-chain representation study','Finite six-chain support-association risk study')
    controller=replace(controller,'resources=None):\n    record=dict','resources=None,resource_alias=None):\n    record=dict')
    controller=replace(controller,'local_limit=9','local_limit=6')
    controller=replace(controller,"    save(root/'LIVE.json',record)","    record['registry_owner']=str(root.resolve())\n    record['registry_schema']='context_association_risk_v1'\n    save(root/'LIVE.json',record)\n    if resource_alias is not None:save(Path(resource_alias),record)")
    controller=replace(controller,"    owner=identity();save(root/'DRIVER.json',owner);active={};peak=0", "    alias=Path(s['resource_alias'])\n    old=Path(s['original_alias_phase'])\n    require(alias.resolve()==old.resolve()/'LIVE.json','Declared existing resource alias only')\n    require((old/'COMPLETED.json').exists(),'Old alias owner must be normally completed')\n    if (old/'DRIVER.json').exists():require(not alive(read(old/'DRIVER.json')),'Never overwrite active old alias owner')\n    if alias.exists():\n        previous=read(alias)\n        require(previous.get('registry_owner') in (None,str(root.resolve())),'Resource alias has another new owner')\n        require(not any(alive(v) for v in previous.get('running',{}).values()),'Resource alias has actual live workers')\n    owner=identity();save(root/'DRIVER.json',owner);active={};peak=0")
    controller=replace(controller,"live(root,active,len(ready),state['completed_segments'],peak,resources)","live(root,active,len(ready),state['completed_segments'],peak,resources,s['resource_alias'])")
    controller=replace(controller,'new_causal_factors=2,new_factorial_configs=3,actual_chains=9','new_supervision_interventions=1,paired_risk_roles=2,actual_chains=6')
    controller=replace(controller,'current_metrics=m[\'metrics\'],adjacent=adjacent','selection_prediction_branch=\'matched_correct_support\',wrong_branch_metric_used_as_reward=False,current_metrics=m[\'metrics\'],adjacent=adjacent')
    put('controller.py',controller)
    metric=(OLD/'external_metric.py').read_text(encoding='utf-8-sig')
    metric=replace(metric,"    require(not any(k in r for k in ('metrics','inner_score','selection_y'))", "    require(r.get('selection_prediction_branch')=='matched_correct_support','Only correct support branch can earn a reward')\n    require(not any(k in r for k in ('metrics','inner_score','selection_y'))")
    metric=replace(metric,"record=dict(scope='own_inner_only_external_metric',worker_query_truth_physically_absent=True,", "record=dict(scope='own_inner_only_external_metric',selection_prediction_branch='matched_correct_support',\n        wrong_branch_or_hinge_used_for_reward=False,worker_query_truth_physically_absent=True,")
    put('external_metric.py',metric)
    prepare=(OLD/'prepare.py').read_text(encoding='utf-8-sig')
    prepare=replace(prepare,'Prepare nine fresh structural chains','Prepare six fresh support-association supervision chains')
    prepare=replace(prepare,'Existing off-arm controls','Existing ordinary-risk controls')
    prepare=replace(prepare,"require(tests.get('status')=='passed' and len(tests.get('checks',[]))==10\n            and all(c['passed'] for c in tests['checks']),'Actual ten worker/model engineering tests required')", "require(tests.get('status')=='passed' and len(tests.get('checks',[]))>=10\n            and all(c['passed'] for c in tests['checks']),'Passed necessary association worker/model engineering tests required')\n    require({'association_model.py','worker.py','recovery_model.py','deep_model.py','column_runtime.py','common.py'} <= set(tests['sources']),'All model and worker dependencies must be bound by actual tests')")
    prepare=replace(prepare,"len(configs)==3,'Exactly three new finite hypotheses'", "len(configs)==2,'Exactly two paired finite risk roles'")
    prepare=replace(prepare,"len({c['id'] for c in configs})==3", "len({c['id'] for c in configs})==2")
    prepare=replace(prepare,"    core=read(CORE/'SESSION.json')", "    require({c.get('association_risk') for c in configs}=={'ordinary_two_forward','margin_association'},'Declared paired association intervention only')\n    require(all(c.get('query_bypass') is False and c.get('support_residual') is True and c.get('association_beta')==.1 and c.get('association_margin')==.001 for c in configs),'Same residual-label no-bypass graph and source-fixed risk constants')\n    core=read(CORE/'SESSION.json')")
    prepare=replace(prepare,"'recovery_model.py','worker.py'", "'recovery_model.py','association_model.py','worker.py'")
    prepare=replace(prepare,"len(records)==9,'Nine actual new finite chains'", "len(records)==6,'Six actual new finite chains'")
    prepare=replace(prepare,"'Actual no-retrain off-arm provenance refs required'", "'Actual no-retrain ordinary-risk provenance refs required'")
    prepare=replace(prepare,"schema='blind_worker_external_inner_representation_recovery_v1'", "schema='blind_worker_external_inner_context_association_risk_v1'")
    prepare=replace(prepare,"max_workers=9", "max_workers=6")
    prepare=replace(prepare,"resource_states=[str(TASK/'baseline_recovery/composed_risk_v1/LIVE.json'),str(ROOT/'LIVE.json'),\n                                  str(TASK/'orchestration/deep_v2_run/LIVE.json'),str(TASK/'orchestration/deep_v2_run/STATE.json')],", "resource_states=[str(TASK/'baseline_recovery/composed_risk_v1/LIVE.json'),\n                                  str(TASK/'representation_recovery_v1/LIVE.json'),str(ROOT/'LIVE.json'),\n                                  str(TASK/'orchestration/deep_v2_run/LIVE.json'),str(TASK/'orchestration/deep_v2_run/STATE.json')],\n                 resource_alias=str(TASK/'representation_recovery_v1/LIVE.json'),\n                 original_alias_phase=str(TASK/'representation_recovery_v1'),\n                 selection_prediction_branch='matched_correct_support',wrong_branch_or_hinge_reward_forbidden=True,")
    prepare=replace(prepare,'maximum_new_segments=162','maximum_new_segments=108')
    prepare=replace(prepare,'ready=9','ready=6')
    prepare=replace(prepare,"status='source_frozen_nine_chain_prepared_not_started'", "status='source_frozen_six_chain_prepared_not_started'")
    prepare=replace(prepare,'new_chains=9','new_chains=6,paired_risk_roles=2,new_supervision_interventions=1')
    put('prepare.py',prepare)
    test=(ROOT.parent/'representation_recovery_v1/test_controller.py').read_text(encoding='utf-8-sig')
    test=replace(test,"controller_gates_controls_repaired", "controller_gates_correct_branch")
    test=replace(test,"'recovery_model.py','worker.py'", "'recovery_model.py','association_model.py','worker.py'")
    test=replace(test,"    # Restore the one valid metric receipt after tests; research jobs are absent.", "    # Wrong-branch/hinge diagnostics must never become the prediction reward.\n    diagnostic=copy.deepcopy(result);diagnostic['wrong_FIT_MAE']=1e9;diagnostic['association_hinge']=0.\n    save(out/'RESULT.json',diagnostic)\n    save(packet,dict(scope='own_inner_only_external_metric',job=str(jp),truth=str(truth),truth_sha256=sha(truth),controls=grammar['historical']['dev0']))\n    external_metric.run(packet);require(read(out/'INNER_METRIC.json')['metrics']==actual,'Wrong-branch diagnostics changed reward')\n    wrong=copy.deepcopy(result);wrong['selection_prediction_branch']='deranged_support';save(out/'RESULT.json',wrong)\n    try:external_metric.run(packet)\n    except ValueError as e:require('correct support branch' in str(e),'Wrong branch rejection reason')\n    else:raise ValueError('Wrong support branch accepted as reward')\n    save(out/'RESULT.json',result)\n    # Restore the one valid metric receipt after tests; research jobs are absent.")
    test=replace(test,"'wrong_metricIDs_failclosed','query_truth_worker_packet_failclosed'", "'wrong_metricIDs_failclosed','query_truth_worker_packet_failclosed',\n        'wrong_branch_and_hinge_diagnostics_cannot_change_reward','deranged_support_prediction_flag_failclosed'")
    put('test_controller.py',test)
    record=dict(status='draft_sources_only_not_frozen',old_engine=str(OLD),old_source_hashes={n:sha(OLD/n) for n in ('controller.py','policy.py','external_metric.py','prepare.py')},
        new_source_hashes={n:sha(ROOT/n) for n in ('controller.py','policy.py','external_metric.py','prepare.py','test_controller.py')},
        risk_roles=2,actual_chains=6,source_freeze_called=False,research_training_started=False,query_truth_in_worker=False,
        resource_alias='representation_recovery_v1/LIVE.json; old owner must be normally completed/dead',
        wrong_branch_and_hinge_not_reward=True)
    (ROOT/'ENGINE_DRAFT_RELOCATION.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(record,ensure_ascii=False))

if __name__=='__main__':run()
