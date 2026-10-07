"""Source-only actor -> audited observation -> immutable job -> external admission.

This module never loads tensors, query truth, or an official score.  A model
actor writes a decision; this protocol verifies and consumes it, never chooses
the action.  Root certificates approve exact job bytes, after publication.
"""
from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path

ARMS = ('P', 'C', 'J')
POINTS = (500, 2000, 6000)
ACTIONS = ('continue_matched', 'freeze_observed_C_checkpoint',
           'deepen_new_contract', 'branch_new_contract', 'stop')
DECISION_FIELDS = {'schema','study_sha256','proposal_sha256','source_hashes',
    'scope_id','observation_ref','observation_sha256','feedback_sha256',
    'history_sha256','actor_id','action','completed_step','next_step',
    'selected_step','stop_kind','reason'}

def require(ok, message):
    if not ok: raise ValueError(message)

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''): h.update(block)
    return h.hexdigest()

def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,
        separators=(',', ':'),allow_nan=False).encode('utf-8')).hexdigest()

def ref(path):
    p=Path(path).resolve(); return {'path':str(p),'sha256':sha(p)}

def verify(r):
    require(isinstance(r,dict) and set(r)=={'path','sha256'},'Closed file reference')
    p=Path(r['path']);require(p.is_absolute() and p.is_file() and not p.is_symlink(),'Actual absolute regular file')
    require(len(r['sha256'])==64 and sha(p)==r['sha256'],'Actual file byte hash')
    return p

def read(r): return json.loads(verify(r).read_text(encoding='utf-8'))

def publish(path,value):
    p=Path(path);require(p.is_absolute(),'Absolute output');p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8',newline='\n') as f:
        f.write(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    return ref(p)

def validate_study(study):
    keys={'schema','proposal','source_hashes','actor_id','history_ref','scopes',
          'seed','science_cap','initial_step','allowed_steps','simulation_only'}
    require(set(study)==keys and study['schema']=='model_led_study_v2','Closed study schema')
    verify(study['proposal']);read(study['history_ref'])
    require(study['actor_id'] and study['source_hashes'],'Registered independent actor and exact sources')
    require(study['science_cap']==54000 and study['initial_step']==500 and study['allowed_steps']==list(POINTS),'Fixed prospective budgets')
    require(set(study['scopes'])=={'repeat_f0_inner','repeat_f1_inner','repeat_f2_inner'},'Current three fold scopes')
    for scope in study['scopes'].values():
        require(set(scope)=={'FIT_features','FIT_targets','ordered_FIT_ids'},'FIT-only scope references')
        for r in scope.values():verify(r)
    return study

def common(study,scope):
    return dict(study_sha256=digest(study),proposal_sha256=study['proposal']['sha256'],
                source_hashes=study['source_hashes'],scope_id=scope)

def complete_observation(study,scope,step,proofs,score_ref,output):
    """All proof bytes pass before the already-local score receipt is opened."""
    validate_study(study)
    require(scope=='repeat_f0_inner' and step in POINTS,'Actor reward scope/point')
    require(set(proofs)==set(ARMS),'Complete matched segment before feedback')
    terminal={}; bound={}; paired_origin=[]
    for arm in ARMS:
        pr=proofs[arm];require(set(pr)=={'worker','FIT_audit','query_audit','saved_FIT_audits'},'All saved proofs')
        w=read(pr['worker']);require(w['schema']=='coefficient_candidate_worker_receipt_v1' and w['status']=='completed','Completed worker receipt')
        require(w['scope_id']==scope and w['arm']==arm and w['completed_step']==step,'Matched actual clock')
        require(w['proposal']==study['proposal'] and w['source_hashes']==study['source_hashes'],'Current worker proposal/source')
        require(w['new_updates']==step-w['from_step'] and w['global_updates']==step and w['counts']['updates']==step and w['counts']['parameter_backward_calls']==step,'Actual update/backward ledger')
        job=read(w['request'])
        require(job['proposal']==study['proposal'] and job['source_hashes']==study['source_hashes'] and job['scope_id']==scope and job['arm']==arm and job['to_step']==step,'Worker actual job')
        require(all(job[k]==study['scopes'][scope][k] for k in ('FIT_features','FIT_targets','ordered_FIT_ids')),'Exact current FIT data/IDs')
        require(job['from_step']==w['from_step'] and job['seed']==study['seed'] and (w['from_step'],step) in ((0,500),(500,2000),(2000,6000)),'Actual matched admitted segment')
        paired_origin.append(tuple(w[k] for k in ('initial_model_sha256','initial_optimizer_sha256','initial_RNG_sha256','initial_rowgenerator_sha256')))
        if w['from_step']:
            parent_decision=read(job['actor_decision']);parent_obs=read(parent_decision['observation_ref'])
            require(parent_decision['action']=='continue_matched' and parent_decision['completed_step']==w['from_step'] and parent_decision['next_step']==step,'Actual prior actor continuation')
            parent=parent_obs['terminal'][arm]
            require(job['resume_checkpoint']==parent['checkpoint'] and w['initial_complete_state_sha256']==parent['complete_state_sha256'],'Full terminal optimizer/allRNG resume ancestry')
        verify(w['scalar_trace'])
        require(w['query_features_physically_absent'] is True and w['query_truth_physically_absent'] is True,'Training capsule query isolation')
        require(w.get('simulation_only',False)==study['simulation_only'],'Simulation must be explicit')
        checkpoint=None
        for role in ('FIT','query'):
            a=read(pr[role+'_audit'])
            require(a['schema']=='coefficient_saved_state_audit_v1' and a['passed'] is True,'Passed independent saved audit')
            require(a['scope_id']==scope and a['arm']==arm and a['step']==step and a['audit_role']==role,'Saved audit exact role/clock')
            require(a['proposal']==study['proposal'] and a['source_hashes']==study['source_hashes'],'Saved audit same sources')
            require(a['optimizer_and_allRNG_inspection'] is True and a['state_before_after_same'] is True,'Complete optimizer/allRNG inspection')
            require(a['new_updates']==0 and a['query_truth_loads']==0,'Audit zero update/truth')
            verify(a['checkpoint_ref']);verify({k:a['prediction_ref'][k] for k in ('path','sha256')})
            require(a['complete_state_digest']==w['terminal_complete_state_sha256'],'Worker saved state binding')
            if checkpoint is None:checkpoint=a['checkpoint_ref']
            require(checkpoint==a['checkpoint_ref'],'FIT/query same saved checkpoint')
        records=[r for r in w['checkpoint_records'] if r['step']==step]
        require(len(records)==1 and {k:records[0]['checkpoint'][k] for k in ('path','sha256')}==checkpoint and records[0]['checkpoint']['complete_state_sha256']==w['terminal_complete_state_sha256'],'Actual terminal checkpoint record')
        require(isinstance(pr['saved_FIT_audits'],list) and len(pr['saved_FIT_audits'])==len(w['checkpoint_records']),'Every actual saved point audited')
        expected={r['step']:r['checkpoint'] for r in w['checkpoint_records']}
        require(len(expected)==len(w['checkpoint_records']),'Unique actual saved clocks')
        require(set(expected)=={w['from_step'],step},'Segment initial and terminal saved point coverage')
        seen=set()
        for audit_ref in pr['saved_FIT_audits']:
            a=read(audit_ref);p=a['step'];require(p in expected and p not in seen,'Exact all-saved audit point coverage');seen.add(p)
            require(a['schema']=='coefficient_saved_state_audit_v1' and a['passed'] is True and a['audit_role']=='FIT','All-saved FIT audit passed')
            require(a['scope_id']==scope and a['arm']==arm and a['proposal']==study['proposal'] and a['source_hashes']==study['source_hashes'],'All saved points source/scope/arm exact')
            require(a['checkpoint_ref']=={k:expected[p][k] for k in ('path','sha256')} and a['complete_state_digest']==expected[p]['complete_state_sha256'],'All saved checkpoint bytes/digest exact')
            require(a['optimizer_and_allRNG_inspection'] is True and a['state_before_after_same'] is True and a['new_updates']==0 and a['query_truth_loads']==0,'All saved complete-state zero update audit')
            verify(a['checkpoint_ref']);verify({k:a['prediction_ref'][k] for k in ('path','sha256')})
        terminal[arm]=dict(checkpoint=checkpoint,complete_state_sha256=w['terminal_complete_state_sha256'],proofs=pr)
        bound[arm]={k:([r['sha256'] for r in v] if k=='saved_FIT_audits' else v['sha256']) for k,v in pr.items()}
    if all(read(proofs[a]['worker'])['from_step']==0 for a in ARMS):
        require(len(set(paired_origin))==1,'Matched cold model/optimizer/allRNG/row-generator initialization')
    score=read(score_ref)
    require(set(score)=={'schema','simulation_only','scope_id','step','proof_hashes','metrics','curves','eligible_C'},'Closed own-inner score; no official/outer fields')
    require(score['schema']=='coefficient_local_feedback_v1' and score['simulation_only']==study['simulation_only'],'Actual local feedback role')
    require(score['scope_id']==scope and score['step']==step and score['proof_hashes']==bound,'Score bound to all passed saved proofs')
    require(set(score['metrics'])==set(ARMS) and type(score['eligible_C']) is bool,'All paired feedback')
    for m in score['metrics'].values():
        require(set(m)=={'FIT_joint_score','inner_joint_score','inner_WMAPE','future_score'},'Closed metrics')
        require(m['future_score'] is None,'Unknown future score is null')
        values=[m['FIT_joint_score'],m['inner_joint_score'],*m['inner_WMAPE']]
        require(len(m['inner_WMAPE'])==2 and all(type(v) in (int,float) and math.isfinite(v) for v in values),'Finite actual dual metrics')
    require(set(score['curves'])==set(ARMS),'Paired curve arms')
    for curve in score['curves'].values():
        require(isinstance(curve,list),'Curve list')
        for point in curve:
            require(set(point)=={'step','FIT_joint_score','inner_joint_score'} and point['step'] in POINTS and point['step']<=step,'Only already audited own-inner curve points')
    obs=dict(schema='model_led_observation_v2',**common(study,scope),completed_step=step,
        feedback_ref=score_ref,feedback_sha256=score_ref['sha256'],history_ref=study['history_ref'],
        history_sha256=study['history_ref']['sha256'],terminal=terminal,metrics=score['metrics'],
        curves=score['curves'],eligible_C=score['eligible_C'],simulation_only=study['simulation_only'])
    return publish(output,obs) if output is not None else obs

def validate_decision(study,decision_ref,expected_observation_ref):
    validate_study(study);d=read(decision_ref);o=read(expected_observation_ref)
    require(set(d)==DECISION_FIELDS and d['schema']=='model_budget_decision_v2','Closed independent actor decision')
    for k,v in common(study,'repeat_f0_inner').items():require(d[k]==v and o[k]==v,'Current study/source/scope '+k)
    require(d['actor_id']==study['actor_id'],'Registered actor identity')
    require(d['observation_ref']==expected_observation_ref and d['observation_sha256']==expected_observation_ref['sha256'],'Latest actual observation bytes')
    require(d['feedback_sha256']==o['feedback_sha256'] and d['history_sha256']==o['history_sha256'],'Actual feedback/history binding')
    require(d['completed_step']==o['completed_step'] and d['action'] in ACTIONS and d['reason'],'Actual observed point/action/reason')
    replay=complete_observation(study,o['scope_id'],o['completed_step'],{a:o['terminal'][a]['proofs'] for a in ARMS},o['feedback_ref'],None)
    require(replay==o,'Reverify every observation evidence byte before decision consumption')
    step=d['completed_step'];require(step in POINTS,'Observed legal point')
    if d['action']=='continue_matched':
        require((step,d['next_step']) in ((500,2000),(2000,6000)) and d['selected_step'] is None and d['stop_kind'] is None,'Only prospective matched next point')
    elif d['action']=='freeze_observed_C_checkpoint':
        require(o['eligible_C'] is True and d['selected_step']==step and d['next_step'] is None and d['stop_kind'] is None,'Only eligible already-observed C selection')
    else:
        require(d['next_step'] is None and d['selected_step'] is None,'Branch/deepen/stop cannot dispatch in this contract')
        if d['action']=='stop':require(d['stop_kind'] in ('actor_choice','scientific_gate_stop','administrative_cap'),'Honest stopping role')
        if d['stop_kind']=='administrative_cap':require(step==6000,'Cap is not learned stop')
    return d,o

def make_jobs(study,scope,start,end,decision_ref=None,observation=None,selection_ref=None):
    require(scope in study['scopes'] and 0<=start<end<=6000,'Study scoped update budget')
    jobs=[]
    for arm in ARMS:
        j=dict(schema='coefficient_candidate_job_v2',mode='scientific_fold',scope_kind='fold',
            scope_id=scope,arm=arm,from_step=start,to_step=end,seed=study['seed'],
            proposal=study['proposal'],source_hashes=study['source_hashes'],**study['scopes'][scope])
        if start:
            require(decision_ref is not None and observation is not None,'No automatic continuation')
            j['actor_decision']=decision_ref;j['resume_checkpoint']=observation['terminal'][arm]['checkpoint']
        if selection_ref is not None:j['selection_freeze']=selection_ref
        jobs.append(j)
    return jobs

def bootstrap(study,output_directory):
    validate_study(study);p=Path(output_directory);require(not p.exists(),'Unique bootstrap publication')
    return [publish(p/(j['arm']+'.json'),j) for j in make_jobs(study,'repeat_f0_inner',0,500)]

def consume(study,decision_ref,observation_ref,ledger_directory,science_committed=0):
    d,o=validate_decision(study,decision_ref,observation_ref)
    require(type(science_committed) is int and science_committed>=0,'Actual committed update ledger')
    require(science_committed==3*d['completed_step'],'Complete matched f0 ledger, no hidden/missing committed updates')
    root=Path(ledger_directory);root.mkdir(parents=True,exist_ok=True)
    claim=root/('CONSUMED_'+decision_ref['sha256']+'.json')
    # Exclusive publication BEFORE any job generation. Partial failures remain claimed.
    publish(claim,dict(schema='model_decision_consumption_intent_v2',decision_ref=decision_ref,observation_ref=observation_ref))
    jobs=[];selection=None;action=d['action']
    if action=='continue_matched':
        delta=3*(d['next_step']-d['completed_step'])
        require(science_committed+delta<=study['science_cap'],'Fixed scientific total cap')
        jobs=make_jobs(study,'repeat_f0_inner',d['completed_step'],d['next_step'],decision_ref,o)
    elif action=='freeze_observed_C_checkpoint':
        selection=publish(root/('SELECTION_'+decision_ref['sha256']+'.json'),dict(
            schema='coefficient_selection_freeze_v1',study_sha256=digest(study),
            proposal_sha256=study['proposal']['sha256'],source_hashes=study['source_hashes'],
            selected_arm='C',selected_step=d['selected_step'],decision_ref=decision_ref,
            observation_ref=observation_ref,origin_scope_id='repeat_f0_inner',
            cold_confirmation_required=True,fullFIT_requires_separate_admission=True))
        delta=6*d['selected_step'];require(science_committed+delta<=study['science_cap'],'Confirmation scientific cap')
        for scope in ('repeat_f1_inner','repeat_f2_inner'):jobs+=make_jobs(study,scope,0,d['selected_step'],selection_ref=selection)
    refs=[publish(root/('JOBS_'+decision_ref['sha256'])/(j['scope_id']+'__'+j['arm']+'.json'),j) for j in jobs]
    return publish(root/('COMMIT_'+decision_ref['sha256']+'.json'),dict(schema='model_decision_consumption_v2',
        decision_ref=decision_ref,observation_ref=observation_ref,action=action,stop_kind=d['stop_kind'],
        job_refs=refs,selection_ref=selection,requires_new_contract=action in ('deepen_new_contract','branch_new_contract'),
        actual_dispatched=False,simulation_only=study['simulation_only']))
