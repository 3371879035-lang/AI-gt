"""Prepare three new margin-risk chains, blind workers, and external metrics.

Preparation never launches research training. Existing ordinary-risk controls retain
their actual historical provenance and are not retrained.
"""
from pathlib import Path
import argparse,json,hashlib,os,shutil,sys,time
import numpy as np
ROOT=Path(__file__).resolve().parent
TASK=ROOT.parent
CORE=TASK/'deep_transformer'
RUN=ROOT
PYTHON=r'D:\python\python.exe'
RUNG_POINTS=[0,80,160,320,640,1280,2560,4096,6144,8192,10240,12288,14336,16384,20480,24576,28672,32768]

def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.prepare.partial')
    t.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8');os.replace(t,p)
def require(x,m):
    if not x:raise ValueError(m)

def math_gate():
    from policy import paired_band,decide,priority
    a=np.array([[1.,2.],[3.,4.],[5.,6.]])
    same=paired_band(a,a);require(same['gain']==same['band']==0,'Identity paired gain')
    plus=paired_band(a-.01,a);minus=paired_band(a,a-.01)
    require(abs(plus['gain']-1.)<1e-12 and abs(plus['gain']+minus['gain'])<1e-12,'Combined gain normalization/sign')
    row=dict(completed_steps=4096,rungs=RUNG_POINTS,seconds_per_step=.01,last_adjacent=minus,last_vs_prior_incumbent=minus)
    require(decide(row,1000)['reason']=='cold_observation_grace_not_completed','Do not prune negative coldprefix')
    row['completed_steps']=8192;require(decide(row,1000)['action']=='stop','Paired confident latest and priorbest decline')
    uncertain=dict(gain=0.,band=1.,lower=-1.,upper=1.)
    row.update(last_adjacent=uncertain,last_vs_prior_incumbent=uncertain,parent_band=1000)
    require(decide(row,1000)['action']=='deepen','Uncertain checkpoint evidence is not parentnoise plateau')
    require(decide(row,0)['reason']=='insufficient_wall_time','Walltime guard')
    row['completed_steps']=32768;require(decide(row,1000)['reason']=='predeclared32768cap_completed','No cap extension')
    low=dict(row,completed_steps=160);high=dict(row,completed_steps=320)
    require(priority(low)>priority(high),'Fair minimum coldexposure across arms')
    return ['paired_identity_and_score_sign','cold8192_no_effect_prune','confident_actual_checkpoint_decline',
            'uncertainty_not_parentvariance_plateau','deadline_and32768cap','equal_cold_observation_priority']

def actual_ordinary_checkpoints(controls):
    """Index only measured historical rungs, retaining their original sources.

    Existing ordinary models are never re-bound to the new source or re-trained.
    An unavailable later ordinary rung remains unavailable, not a score estimate.
    """
    require(len(controls)==3 and {r['fold'] for r in controls}=={'dev0','dev1','dev2'},'Three actual old ordinary chains')
    by_fold={}
    for control in controls:
        fold=control['fold'];phase=Path(control['result']).parents[2];session=read(phase/'SESSION.json')
        require(session['sources']==control['source_hashes'],'Original ordinary sources')
        for name,h in session['sources'].items():require(sha(Path(session['snapshot'])/name)==h,'Original ordinary frozen source '+name)
        actual={}
        prefix='inner_'+control['actual_control_config']['id']+'_'+fold+'__to'
        for out in sorted((phase/'results').glob(prefix+'*')):
            if not (out/'RESULT.json').is_file():continue
            r=read(out/'RESULT.json');step=int(r['completed_steps'])
            require(r['stage']=='inner' and r['fold']==fold and r['sources']==session['sources'] and
                    r['config']==control['actual_control_config'],'Actual ordinary checkpoint identity')
            require(step<=control['max_completed_steps'] and step in RUNG_POINTS,'Only measured ordinary checkpoint budgets')
            for name,key in [('model.pkl','model_sha256'),('checkpoint.pkl','checkpoint_sha256'),
                             ('prediction.npz','prediction_sha256'),('CURVES.json','curves_sha256'),('STAGES.json','stage_events_sha256')]:
                require(sha(out/name)==r[key],'Historical ordinary artifact '+name)
            m=read(out/'INNER_METRIC.json')
            require(m['worker_RESULT_sha256']==sha(out/'RESULT.json') and m['completed_steps']==step and
                    not m['outer_truth_opened'],'Actual external ordinary metric source')
            require(sha(m['loss_path'])==m['loss_sha256'],'Actual ordinary saved loss')
            actual[str(step)]=dict(result=str(out/'RESULT.json'),result_sha256=sha(out/'RESULT.json'),
                prediction=str(out/'prediction.npz'),prediction_sha256=r['prediction_sha256'],
                metric=str(out/'INNER_METRIC.json'),metric_sha256=sha(out/'INNER_METRIC.json'),
                source_hashes=r['sources'],completed_steps=step,elapsed_seconds=r['elapsed_seconds'],
                actual_old_config=r['config'],equal_actual_FLOPs_claimed=False)
        require('0' in actual and str(control['max_completed_steps']) in actual,'Actual observed old ordinary endpoints')
        by_fold[fold]=dict(observed_max_steps=control['max_completed_steps'],checkpoints=actual,
                           unknown_later_checkpoints_not_fabricated=True,original_source_preserved=True)
    return by_fold

def prepare():
    require(not(ROOT/'SESSION.json').exists(),'Already frozen/prepared; never overwrite')
    require(not(ROOT/'DRIVER.json').exists(),'No preparation over actualdriver')
    grammar=read(ROOT/'GRAMMAR.json');tests=read(ROOT/'MODEL_TESTS.json')
    require(tests.get('passed') is True and tests.get('tests')==14
            and tests.get('failures')==0 and tests.get('errors')==0,'Actual fourteen association worker/model tests required')
    require(tests.get('optimizer_RNG_resume_exact') and tests.get('ordinary_old_short_trajectory_bitexact')
            and not tests.get('official_FIT_read') and not tests.get('query_or_outer_truth_read'),
            'Necessary resume/control/isolation engineering gates')
    require({'association_model.py','worker.py','recovery_model.py','deep_model.py','column_runtime.py','common.py'} <= set(tests['sources']),'All model and worker dependencies must be bound by actual tests')
    for name,h in tests['sources'].items():require(sha(ROOT/name)==h,'Tested worker/model source changed '+name)
    actual_tests=read(ROOT/'ACTUAL_FIT_EQUIVALENCE_GATE.json')
    require(actual_tests['passed'] and actual_tests['actualfoldchecks']==3 and actual_tests['updates_per_arm_per_fold']==2
            and actual_tests['tensor_gradients_AdamW_RNG_bitexact'] and actual_tests['query_truth_physically_absent']
            and not actual_tests['outer_truth_opened'] and not actual_tests['new_research_worker_started'],
            'Three actual FIT tiny risk/gradient/optimizer/RNG ordinary-equivalence checks required')
    for name,h in actual_tests['source_hashes'].items():require(sha(ROOT/name)==h,'Actual tested source changed '+name)
    resource_tests=read(ROOT/'RESOURCE_TESTS.json')
    require(resource_tests['status']=='passed' and resource_tests['check_count']==6
            and all(c['passed'] for c in resource_tests['checks']),'Shared resource engineering tests required')
    require(sha(ROOT/'resource_gate.py')==resource_tests['helper_sha256'],'Tested resource helper source')
    controller_tests=read(ROOT/'CONTROLLER_TESTS.json')
    require(controller_tests['passed'] and controller_tests['model_optimizer_updates']==0,'Actual blindworker/externalmetric contract gates required')
    for name,h in controller_tests['sources'].items():require(sha(ROOT/name)==h,'Tested final controller contract source changed '+name)
    configs=grammar.get('new_configs',grammar.get('grammar'))
    require(isinstance(configs,list) and len(configs)==1,'Exactly one new finite margin intervention')
    require(len({c['id'] for c in configs})==1,'Unique fixed hypothesis IDs')
    require(all(c['origin']=='time' and c['mechanism']=='row_only' and c['max_steps']==32768 for c in configs),
            'Declared row-only Time mechanisms/finitecap')
    require(all(c['checkpoints']==RUNG_POINTS for c in configs),'Own completed checkpoint schedule unchanged')
    require({c.get('association_risk') for c in configs}=={'margin_association'},'Only margin chains are newly trained')
    require({c.get('association_risk') for c in grammar['all_configs']}=={'ordinary_two_forward','margin_association'},
            'Both source-declared risk roles retained, ordinary only a historical control')
    require(all(c.get('query_bypass') is False and c.get('support_residual') is True and c.get('association_beta')==.1 and c.get('association_margin')==.001 for c in configs),'Same residual-label no-bypass graph and source-fixed risk constants')
    core=read(CORE/'SESSION.json')
    for name,h in core['sources'].items():require(sha(Path(core['snapshot'])/name)==h,'Frozen originalbase source')
    # Both sibling drivers use one literal shared-lock implementation, byte exact.
    sibling=TASK/'baseline_recovery/composed_risk_v1/resource_gate.py'
    require(sibling.exists() and sha(ROOT/'resource_gate.py')==sha(sibling),'Shared resource transaction source differs')
    names=['common.py','column_runtime.py','deep_model.py','recovery_model.py','association_model.py','worker.py',
           'resource_gate.py','policy.py','controller.py','external_metric.py','prepare.py']
    require(all((ROOT/name).is_file() for name in names),'Complete model/worker/controller source required')
    checks=math_gate()
    for name in names:compile((ROOT/name).read_text(encoding='utf-8-sig'),str(ROOT/name),'exec')
    snap=ROOT/'snapshot';require(not snap.exists(),'Do not overwrite an existing sourcefreeze');snap.mkdir()
    for name in names:shutil.copyfile(ROOT/name,snap/name)
    sources={name:sha(snap/name) for name in names}
    plans={};records={};order=0;baselines={}
    for fold in ('dev0','dev1','dev2'):
        plan=core['plans'][fold];require(sha(plan['inner'])==plan['inner_sha256'],'Actual folded inner input identity')
        z=np.load(plan['inner'],allow_pickle=False)
        require(set(z.files)=={'fit_x','fit_y','fit_ids','query_x','query_ids','selection_y','parent_prediction'},'Audited actual core inner schema')
        require(not(set(z['fit_ids'])&set(z['query_ids'])) and np.array_equal(z['parent_prediction'],z['query_x'][:,22:24]),'Actual FIT/query roles and teachercontrol')
        blind=ROOT/'blind_data'/(fold+'_inner.npz');truth=ROOT/'metric_only'/(fold+'_inner.npz')
        blind.parent.mkdir(exist_ok=True);truth.parent.mkdir(exist_ok=True)
        np.savez_compressed(blind,**{k:z[k] for k in ('fit_x','fit_y','fit_ids','query_x','query_ids')})
        np.savez_compressed(truth,y=z['selection_y'],query_ids=z['query_ids'])
        require(set(np.load(blind,allow_pickle=False).files)=={'fit_x','fit_y','fit_ids','query_x','query_ids'},'Worker truth physically absent')
        plans[fold]=dict(blind_inner=str(blind),blind_inner_sha256=sha(blind),metric_truth=str(truth),metric_truth_sha256=sha(truth),
                         original_own_inner_packet_sha256=plan['inner_sha256'],query_ID_sha256=hashlib.sha256(z['query_ids'].tobytes()).hexdigest())
        baselines[fold]={}
        for kind,control in grammar['historical'][fold].items():
            require(sha(control['result'])==control['result_sha256'] and sha(control['prediction'])==control['prediction_sha256'],
                    'Actual historical own-inner control identity '+kind)
            result=read(control['result']);require(result['stage']=='inner' and result['fold']==fold,'Historical control only actual own-inner')
            prediction=np.load(control['prediction'],allow_pickle=False)
            require(np.array_equal(prediction['query_ids'],z['query_ids']),'Historical same-fold query IDs '+kind)
            weights=np.abs(z['selection_y']-prediction['prediction']).sum(0)/np.abs(z['selection_y']).sum(0)
            baselines[fold][kind]=dict(wmape_iron=float(weights[0]),wmape_time=float(weights[1]),score=float(100-50*weights.sum()),
                source_RESULT_sha256=control['result_sha256'],source_prediction_sha256=control['prediction_sha256'],
                source_result=control['result'],same_fold_query_ID_exact=True)
        for config in configs:
            jid='inner_'+config['id']+'_'+fold
            job=dict(id=jid,job_id=jid,fold=fold,stage='inner',config=config,seed=core['seed'],
                     sources=sources,snapshot=str(snap),data=str(blind),data_sha256=sha(blind),resource_threads=1)
            require(not any('truth' in k or 'selection' in k for k in job),'Blind worker job schema')
            records[jid]=dict(base_job=job,status='ready',completed_steps=-1,rungs=RUNG_POINTS,seconds_per_step=.12,
                              new_points=0,feedback=[],created_order=order,best_metrics=None);order+=1
    require(len(records)==3,'Three actual new finite chains')
    # Keep actual controls as source references only, not fresh queued arms.
    controls=grammar.get('control_refs',[])
    require(controls,'Actual no-retrain ordinary-risk provenance refs required')
    ordinary=actual_ordinary_checkpoints(controls)
    worker_tests_sha=sha(ROOT/'MODEL_TESTS.json')
    gate=dict(passed=True,model_worker_gate_sha256=worker_tests_sha,controller_math_checks=checks,
        actual_FIT_equivalence_gate_sha256=sha(ROOT/'ACTUAL_FIT_EQUIVALENCE_GATE.json'),
        actual_FIT_equivalence_three_fold_two_updates=True,full_old_trajectory_rebuilt=False,
        all_worker_query_truth_physically_absent=True,metric_truth_only_in_separate_interpreter=True,
        shared_resource_gate_sha256=sha(ROOT/'RESOURCE_TESTS.json'),shared_resource_checks=6,
        controller_protocol_gate_sha256=sha(ROOT/'CONTROLLER_TESTS.json'),controller_protocol_checks=len(controller_tests['checks']),
        engineering_repairs_sha256=sha(ROOT/'PRE_FREEZE_ENGINEERING_REPAIRS.json'),method_readme_sha256=sha(ROOT/'README.md'),
        shared_resource_source_sha256=sha(ROOT/'resource_gate.py'),source_hashes=sources,
        research_training_started=False,existing_controls_retrained=False,
        conditional_CI_not_independent_training_variance=True)
    write(ROOT/'CONTROLLER_ENGINEERING_GATE.json',gate)
    session=dict(schema='blind_worker_external_inner_context_association_risk_v1',snapshot=str(snap),sources=sources,
                 grammar=configs,declared_risk_roles=grammar['all_configs'],plans=plans,seed=core['seed'],control_refs=controls,
                 ordinary_actual_checkpoints=ordinary,
                 historical_same_fold_own_inner_controls=baselines,
                 historical_source_refs=grammar['historical'],
                 deadline_iso='2026-10-03T03:00:00+00:00',max_workers=3,global_task_limit=14,
                 minimum_free_gb=3.,start_below_cpu_percent=92.,worker_threads=1,
                 resource_states=[str(TASK/'baseline_recovery/composed_risk_v1/LIVE.json'),
                                  str(TASK/'representation_recovery_v1/LIVE.json'),str(ROOT/'LIVE.json'),
                                  str(TASK/'orchestration/deep_v2_run/LIVE.json'),str(TASK/'orchestration/deep_v2_run/STATE.json')],
                 resource_alias=str(TASK/'representation_recovery_v1/LIVE.json'),
                 original_alias_phase=str(TASK/'representation_recovery_v1'),
                 selection_prediction_branch='matched_correct_support',wrong_branch_or_hinge_reward_forbidden=True,
                 initial_cold_grace_steps=8192,maximum_steps=32768,maximum_new_segments=54,
                 actual_historical_ordinary_chains_reused=3,old_ordinary_training_repeated=False,equal_actual_FLOPs_claimed=False,
                 learning_rate_seed_dimensions_unchanged=True,outer_reward_forbidden=True,official_reward_forbidden=True,
                 original_confirmation_used=False,development_folds_reused=True,
                 source_of_policy_confidence='Actual latest-vs-adjacent/prior-incumbent same-ID own-inner loss; conditional reused development evidence',
                 full_DreamRSI_RRSI_replication=False,unknown_future_scores_not_fabricated=True,
                 grammar_sha256=sha(ROOT/'GRAMMAR.json'),engineering_gate_sha256=sha(ROOT/'CONTROLLER_ENGINEERING_GATE.json'))
    write(ROOT/'SESSION.json',session);write(ROOT/'STATE.json',dict(jobs=records,events=[],completed_segments=0,prepared_only=True))
    write(ROOT/'LIVE.json',dict(running={},ready=3,completed_segments=0,prepared_not_started=True))
    ready=dict(status='source_frozen_three_new_margin_chains_prepared_not_started',snapshot=str(snap),sources=sources,
               new_chains=3,paired_risk_roles=2,new_supervision_interventions=1,actual_historical_ordinary_chains_reused=3,
               existing_control_training_repeated=0,equal_actual_FLOPs_claimed=False,
               run_command=[PYTHON,'-X','utf8','-B',str(snap/'controller.py'),'run','--run-dir',str(ROOT)],
               snapshot_command=[PYTHON,'-X','utf8','-B',str(snap/'controller.py'),'snapshot','--run-dir',str(ROOT)],
               research_training_started=False,source_gate_sha256=sha(ROOT/'CONTROLLER_ENGINEERING_GATE.json'))
    write(ROOT/'READY.json',ready);print(json.dumps(ready,ensure_ascii=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','math-test']);a=p.parse_args()
    if a.action=='prepare':prepare()
    else:print(json.dumps(dict(passed=True,checks=math_gate(),training_started=False)))
