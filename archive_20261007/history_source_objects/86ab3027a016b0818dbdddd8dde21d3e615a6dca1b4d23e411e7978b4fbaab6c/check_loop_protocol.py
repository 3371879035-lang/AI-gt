"""Necessary pure guards and one actual native ZERO-update protocol child.

All scores and evidence here are explicit synthetic fixtures; no model, data,
query truth, GPU, scientific update, or Root scientific authority is used.
"""
import copy,json,sys,time,uuid
from pathlib import Path
from loop_protocol import *
from native_dispatch import dispatch,prepare,inspect_identity

BASE=Path(__file__).resolve().parent
RUN=BASE/('checks_'+uuid.uuid4().hex)
RUN.mkdir()
checks=[]
def rejected(name,fn):
    try:fn()
    except (ValueError,FileExistsError,FileNotFoundError,TypeError,KeyError) as e:
        checks.append({'name':name,'passed':True,'rejection':str(e)});return
    raise AssertionError(name+' unexpectedly accepted')
def out(name,value):return publish(RUN/name,value)
def fixture_observation(study,step=500,bad=None):
    proof={};metric={};curves={}
    for arm in ARMS:
        ck=out(arm+'_checkpoint.json',{'simulation_only':True,'fullstate':'synthetic optimizer/allRNG placeholder'})
        ck0=out(arm+'_checkpoint0.json',{'simulation_only':True,'fullstate':'synthetic initial fullstate placeholder'})
        pred=out(arm+'_prediction.json',{'simulation_only':True,'prediction':[]})
        job=make_jobs(study,'repeat_f0_inner',0,step)[ARMS.index(arm)]
        jr=out(arm+'_job.json',job);trace=out(arm+'_trace.json',{'simulation_only':True,'samples':[]})
        w=dict(schema='coefficient_candidate_worker_receipt_v1',status='completed',simulation_only=True,
            scope_id='repeat_f0_inner',arm=arm,completed_step=step,from_step=0,new_updates=step,global_updates=step,
            counts={'updates':step,'parameter_backward_calls':step},proposal=study['proposal'],source_hashes=study['source_hashes'],
            initial_model_sha256='b'*64,initial_optimizer_sha256='c'*64,initial_RNG_sha256='d'*64,initial_rowgenerator_sha256='e'*64,
            request=jr,scalar_trace=trace,checkpoint_records=[{'step':0,'checkpoint':dict(**ck0,complete_state_sha256='f'*64)},{'step':step,'checkpoint':dict(**ck,complete_state_sha256='a'*64)}],
            terminal_complete_state_sha256='a'*64,query_features_physically_absent=True,query_truth_physically_absent=True)
        proof[arm]={'worker':out(arm+'_RESULT.json',w),'saved_FIT_audits':[]}
        for role in ('FIT','query'):
            a=dict(schema='coefficient_saved_state_audit_v1',passed=not(bad==arm+role),scope_id='repeat_f0_inner',arm=arm,
                step=step,audit_role=role,proposal=study['proposal'],source_hashes=study['source_hashes'],
                optimizer_and_allRNG_inspection=True,state_before_after_same=True,new_updates=0,query_truth_loads=0,
                checkpoint_ref=ck,prediction_ref=pred,complete_state_digest='a'*64)
            proof[arm][role+'_audit']=out(arm+'_'+role+'_AUDIT.json',a)
            if role=='FIT':proof[arm]['saved_FIT_audits'].append(proof[arm][role+'_audit'])
        a0=copy.deepcopy(a);a0.update(step=0,audit_role='FIT',checkpoint_ref=ck0,complete_state_digest='f'*64)
        proof[arm]['saved_FIT_audits'].insert(0,out(arm+'_FIT_AUDIT0.json',a0))
        metric[arm]={'FIT_joint_score':97.0,'inner_joint_score':95.0,'inner_WMAPE':[.05,.05],'future_score':None}
        curves[arm]=[{'step':step,'FIT_joint_score':97.0,'inner_joint_score':95.0}]
    s=out('SCORE.json',dict(schema='coefficient_local_feedback_v1',simulation_only=True,scope_id='repeat_f0_inner',step=step,
        proof_hashes={a:{k:([x['sha256'] for x in r] if k=='saved_FIT_audits' else r['sha256']) for k,r in pr.items()} for a,pr in proof.items()},metrics=metric,curves=curves,eligible_C=False))
    return proof,s

proposal=out('proposal.json',{'simulation_only':True});history=out('history.json',{'simulation_only':True,'prior_metrics':None})
data={k:out(k+'.json',{'simulation_only':True}) for k in ('FIT_features','FIT_targets','ordered_FIT_ids')}
study=dict(schema='model_led_study_v2',proposal=proposal,source_hashes={'fixture.py':'b'*64},actor_id='independent_model_actor_fixture',
    history_ref=history,scopes={s:copy.deepcopy(data) for s in ('repeat_f0_inner','repeat_f1_inner','repeat_f2_inner')},
    seed=123,science_cap=54000,initial_step=500,allowed_steps=list(POINTS),simulation_only=True)
proof,score=fixture_observation(study);obs=complete_observation(study,'repeat_f0_inner',500,proof,score,RUN/'OBSERVATION.json')
decision=dict(schema='model_budget_decision_v2',**common(study,'repeat_f0_inner'),observation_ref=obs,observation_sha256=obs['sha256'],
    feedback_sha256=score['sha256'],history_sha256=history['sha256'],actor_id=study['actor_id'],action='continue_matched',
    completed_step=500,next_step=2000,selected_step=None,stop_kind=None,reason='Synthetic protocol fixture, no scientific evidence')
dr=out('DECISION.json',decision)
commit=read(consume(study,dr,obs,RUN/'consume_valid',1500))
require(len(commit['job_refs'])==3,'Three actual published next segment jobs')
for j in commit['job_refs']:
    job=read(j);require(job['from_step']==500 and job['to_step']==2000 and job['actor_decision']==dr and job['resume_checkpoint']==read(obs)['terminal'][job['arm']]['checkpoint'],'Actual next segment interface')
checks.append({'name':'valid_actor_consumption_emits_three_actual_next_jobs','passed':True})
rejected('duplicate_consumption',lambda:consume(study,dr,obs,RUN/'consume_valid',1500))
for name,key,value in [('stale_feedback','feedback_sha256','0'*64),('future_point','next_step',6000),('unknown_score_not_zero','completed_step',2000),('wrong_actor','actor_id','root'),('stale_source','source_hashes',{'bad':'0'*64}),('wrong_scope','scope_id','repeat_f1_inner')]:
    d=copy.deepcopy(decision);d[key]=value;r=out(name+'.json',d)
    rejected(name,lambda r=r:consume(study,r,obs,RUN/name,1500))
rejected('overbudget_or_false_committed_ledger',lambda:consume(study,dr,obs,RUN/'overbudget',54000))
rejected('missing_observation',lambda:validate_decision(study,dr,{'path':str(RUN/'missing.json'),'sha256':'0'*64}))
d=copy.deepcopy(decision);d.update(action='freeze_observed_C_checkpoint',next_step=None,selected_step=500)
rejected('ineligible_C_freeze',lambda:consume(study,out('ineligible.json',d),obs,RUN/'freeze',1500))
bad=read(proof['J']['query_audit']);bad['passed']=False
badref=out('FALSEAUDIT.json',bad);p2=copy.deepcopy(proof);p2['J']['query_audit']=badref
rejected('false_saved_audit_before_feedback',lambda:complete_observation(study,'repeat_f0_inner',500,p2,score,None))
bad=read(proof['P']['FIT_audit']);bad['optimizer_and_allRNG_inspection']=False
p3=copy.deepcopy(proof);p3['P']['FIT_audit']=out('INCOMPLETE_STATE.json',bad)
rejected('incomplete_optimizer_allRNG',lambda:complete_observation(study,'repeat_f0_inner',500,p3,score,None))
bad=read(proof['P']['FIT_audit']);bad['checkpoint_ref']=read(proof['J']['FIT_audit'])['checkpoint_ref']
p4=copy.deepcopy(proof);p4['P']['FIT_audit']=out('WRONG_CHECKPOINT.json',bad)
rejected('checkpoint_mismatch',lambda:complete_observation(study,'repeat_f0_inner',500,p4,score,None))
p5=copy.deepcopy(proof);p5['C']['saved_FIT_audits']=[]
rejected('missing_any_saved_point',lambda:complete_observation(study,'repeat_f0_inner',500,p5,score,None))
bad=read(proof['C']['worker']);bad['initial_RNG_sha256']='9'*64
p6=copy.deepcopy(proof);p6['C']['worker']=out('UNPAIRED_INITIAL_RNG.json',bad)
rejected('unpaired_cold_initial_RNG',lambda:complete_observation(study,'repeat_f0_inner',500,p6,score,None))
badscore=read(score);badscore['official_score']=96.5
rejected('official_reward_forbidden',lambda:complete_observation(study,'repeat_f0_inner',500,proof,out('OFFICIAL_FORBIDDEN.json',badscore),None))
badscore=read(score);badscore['metrics']['C']['future_score']=0
rejected('unknown_future_must_null',lambda:complete_observation(study,'repeat_f0_inner',500,proof,out('UNKNOWN_BAD.json',badscore),None))
d=copy.deepcopy(decision);d.update(action='stop',next_step=None,stop_kind='actor_choice')
stopcommit=read(consume(study,out('VALID_STOP.json',d),obs,RUN/'valid_stop',1500))
require(stopcommit['job_refs']==[] and stopcommit['actual_dispatched'] is False,'Actual actor stop no jobs')
checks.append({'name':'legal_actor_stop_no_dispatch','passed':True})
d=copy.deepcopy(decision);d.update(action='stop',next_step=None,stop_kind='administrative_cap')
rejected('administrative_cap_not_learned_at500',lambda:consume(study,out('FALSE_CAP.json',d),obs,RUN/'falsecap',1500))
for action in ('branch_new_contract','deepen_new_contract'):
    d=copy.deepcopy(decision);d.update(action=action,next_step=None)
    c=read(consume(study,out(action+'.json',d),obs,RUN/action,1500))
    require(c['requires_new_contract'] is True and c['job_refs']==[],'No parameter rescue/new source inside old study')
    checks.append({'name':action+'_requires_new_contract_no_oldstudy_dispatch','passed':True})
# A separate explicitly synthetic eligible observation exercises cold f1/f2
# confirmation dispatch, never pretending these are actual model metrics.
eligible=read(score);eligible['eligible_C']=True;es=out('ELIGIBLE_FIXTURE_SCORE.json',eligible)
eo=complete_observation(study,'repeat_f0_inner',500,proof,es,RUN/'ELIGIBLE_OBS.json')
d=copy.deepcopy(decision);d.update(action='freeze_observed_C_checkpoint',next_step=None,selected_step=500,
    observation_ref=eo,observation_sha256=eo['sha256'],feedback_sha256=es['sha256'])
cf=read(consume(study,out('VALID_SELECTION.json',d),eo,RUN/'valid_selection',1500))
require(len(cf['job_refs'])==6,'Six matched cold confirmation jobs')
for j in cf['job_refs']:
    value=read(j);require(value['from_step']==0 and value['to_step']==500 and value.get('resume_checkpoint') is None and value['selection_freeze']==cf['selection_ref'],'Cold same-epoch confirmation')
checks.append({'name':'legal_observed_selection_six_cold_confirmation_jobs','passed':True})

# One real subprocess through exact candidate API argv, zero model/updates.
src=RUN/'fixture_source';src.mkdir();worker=src/'candidate_worker.py'
worker.write_text("import argparse,json,time\nfrom pathlib import Path\np=argparse.ArgumentParser()\nfor k in ('request','request-sha256','admission','admission-sha256','outdir'):p.add_argument('--'+k,required=True)\na=p.parse_args();time.sleep(.3);o=Path(a.outdir);o.mkdir();(o/'RESULT.json').write_text(json.dumps({'simulation_only':True,'actual_scientific_updates':0,'actual_engineering_updates':0,'request':a.request,'request_sha256':a.request_sha256,'admission_sha256':a.admission_sha256}))\n",encoding='utf-8')
j=dict(schema='coefficient_candidate_job_v2',mode='engineering_cpu_FIT_zero',scope_kind='fold',scope_id='fixture_only',arm='C',from_step=0,to_step=0,
    seed=123,proposal=proposal,source_hashes={'candidate_worker.py':sha(worker)},**data)
jr=out('NATIVE_JOB.json',j)
a=dict(schema='coefficient_root_admission_v1',passed=True,approved_by='root',simulation_only=True,kind='engineering',
    request_sha256=jr['sha256'],request_path=jr['path'],proposal_sha256=proposal['sha256'],source_hashes=j['source_hashes'],
    scope_id=j['scope_id'],scope_kind=j['scope_kind'],arms=['C'],from_step=0,to_step=0,science_updates=0,engineering_updates=0)
ar=out('FIXTURE_ONLY_ADMISSION.json',a)
rejected('missing_actual_Root_certificate_zero_launch',lambda:prepare(jr,None,src,sys.executable,RUN/'missingout',True))
stale=copy.deepcopy(a);stale['request_sha256']='0'*64
rejected('stale_whole_job_certificate_zero_launch',lambda:prepare(jr,out('STALE_CERT.json',stale),src,sys.executable,RUN/'staleout',True))
child,identity=dispatch(jr,ar,src,sys.executable,RUN/'native_child_out',RUN/'native_ledger',fixture=True)
require(child.wait(timeout=15)==0,'Own zero-update child exit0')
actual=json.loads((RUN/'native_child_out'/'RESULT.json').read_text())
require(actual['actual_scientific_updates']==actual['actual_engineering_updates']==0 and actual['request_sha256']==jr['sha256'],'Actual child job/certificate argv consumed')
checks.append({'name':'actual_literal_argv_native_child_zero_updates','passed':True,'identity_ref':identity,'RESULT':ref(RUN/'native_child_out'/'RESULT.json')})
rejected('duplicate_native_dispatch',lambda:dispatch(jr,ar,src,sys.executable,RUN/'another_out',RUN/'native_ledger',True))
require(inspect_identity(identity)=='confirmed_absent','Own completed child confirmed absent')
checks.append({'name':'completed_own_identity_confirmed_absent','passed':True})
import psutil
original_Process=psutil.Process
def denied(*args,**kwargs):raise psutil.AccessDenied(pid=child.pid)
psutil.Process=denied
try:require(inspect_identity(identity)=='identity_unknown','AccessDenied is unknown, never dead')
finally:psutil.Process=original_Process
checks.append({'name':'unknown_identity_never_claimed_dead','passed':True})
receipt=out('CHECK_RECEIPT.json',dict(schema='model_led_loop_protocol_checks_v2',passed=True,simulation_only=True,
    checks=checks,actual_model_updates=0,actual_scientific_updates=0,actual_GPU_calls=0,
    real_native_zero_update_children=1,source_hashes={p.name:sha(p) for p in (BASE/'loop_protocol.py',BASE/'native_dispatch.py',BASE/'loop_cli.py',Path(__file__))}))
print(json.dumps(receipt,ensure_ascii=False))
