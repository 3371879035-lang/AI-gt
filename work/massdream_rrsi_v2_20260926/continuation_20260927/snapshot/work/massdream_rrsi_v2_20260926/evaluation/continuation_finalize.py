"""Freeze target-wise confirmation and redream ONLY completed development data.

The historical confirmation split was used by older studies; it is not a new
external sample. This module never sends confirmation outcomes to the generator.
"""
from __future__ import annotations
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import copy,json,sys,time,argparse
from pathlib import Path
from datetime import datetime,timezone
HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))
import engine_calibration as engine
import run as legacy
from calibration_experiment import REPO,OUT,read,write,sha
from resume_search_driver import SEARCH,usable_result,calibration_spec
from isolated_execution import run_jobs
FINAL=OUT/'confirmation'


def admissible_replay_records(rows):
    return [r for r in rows if r.get('split_role','development')=='development' and usable_result(r)]


def select_confirmation(rows):
    valid=admissible_replay_records(rows);chosen=[];seen=set()
    # A zero score on an unchanged target is not a specialist discovery.
    for objective,scope in [('delta_iron','iron'),('delta_score','original'),('delta_time','time')]:
        pool=[r for r in valid if r['outcome'][objective]!=0 and (scope=='original' or r['recipe'].get('target_scope','both') in ('both',scope))]
        if objective=='delta_score':pool=[r for r in pool if r['outcome'][objective]>0]
        if not pool:continue
        r=max(pool,key=lambda r:(r['outcome'][objective],r['id']))
        deploy=r['recipe'].get('target_scope','both') if scope=='original' else scope
        key=(r['id'],deploy)
        if key in seen:continue
        seen.add(key)
        chosen.append({'source_id':r['id'],'objective':objective,'deployment_scope':deploy,'development_outcome':r['outcome']})
    return chosen


def freeze():
    if (FINAL/'FROZEN.json').exists():raise FileExistsError('Confirmation is already frozen')
    rows=read(SEARCH/'RESULTS.json');lookup={r['id']:r for r in rows};selected=select_confirmation(rows)
    for s in selected:
        parent=lookup[s['source_id']];r=copy.deepcopy(parent['recipe']);r['target_scope']=s['deployment_scope']
        s['recipe']=r;s['id']='confirm_'+s['source_id']+'_'+s['deployment_scope']
        s['prediction_interpretation']='Target-wise selection frozen before this confirmation run, not a new learned architecture.'
        if r['family']=='teacher_calibration':
            s['spec']=calibration_spec(r,s['id']);write(FINAL/'specs'/f"{s['id']}.json",s['spec'])
    write(FINAL/'FROZEN.json',{'frozen_at':datetime.now(timezone.utc).isoformat(),'development_results_sha256':sha(SEARCH/'RESULTS.json'),
        'source_hashes':legacy.source_hashes(),'selections':selected,'confirmation_split':'original cpu_v2_01 confirmation; historically reused, not new external data',
        'protocol':'No retuning after opening; both specialists and combined scores recorded. Confirmation excluded from redream.'})
    print('FROZEN',[(s['source_id'],s['deployment_scope']) for s in selected],flush=True)


def confirmation():
    frozen=read(FINAL/'FROZEN.json')
    if legacy.source_hashes()!=frozen['source_hashes']:raise ValueError('Frozen inference source changed')
    # Cache heavy common teacher first to avoid two writers retraining it.
    needed={s['recipe'].get('teacher_kind') for s in frozen['selections']}
    caches=[]
    if 'v20y_full' in needed:caches.append({'id':'full_cache','argv':[sys.executable,str(HERE/'full_teacher_round.py'),'cache','--fold','confirmation']})
    if 'v16_components' in needed:caches.append({'id':'component_cache','argv':[sys.executable,str(HERE/'calibration_experiment.py'),'cache','--fold','confirmation']})
    if not (FINAL/'cache_execution/EXECUTION.json').exists():run_jobs(caches,HERE,FINAL/'cache_execution',max_workers=2,timeout_seconds=600)
    jobs=[]
    for s in frozen['selections']:
        if s['recipe']['family']!='teacher_calibration':raise ValueError('This frozen confirmation panel requires an explicit non-calibration adapter')
        script='full_teacher_round.py' if s['recipe']['teacher_kind']=='v20y_full' else 'calibration_experiment.py'
        if (OUT/'jobs'/s['id']/'confirmation/RESULT.json').exists():continue
        jobs.append({'id':s['id'],'argv':[sys.executable,str(HERE/script),'fit','--fold','confirmation','--spec',str(FINAL/'specs'/f"{s['id']}.json")]})
    if jobs:
        attempt=1
        while (FINAL/f'execution_{attempt}').exists():attempt+=1
        run_jobs(jobs,HERE,FINAL/f'execution_{attempt}',max_workers=2,timeout_seconds=600)
    results=[]
    for s in frozen['selections']:
        p=OUT/'jobs'/s['id']/'confirmation/RESULT.json'
        r=read(p) if p.exists() else {'status':'unknown_unfinished','outcome':None}
        results.append({**s,**r,'split_role':'confirmation'})
    write(FINAL/'RESULTS.json',results)
    print('CONFIRMATION',[(r['id'],r['status'],r.get('outcome')) for r in results],flush=True)


def redream():
    dest=OUT/'redream_after_execution'
    if (dest/'SUMMARY.json').exists():print('Existing redream preserved');return
    old=read(SEARCH/'INPUT_HISTORY.json');new=admissible_replay_records(read(SEARCH/'RESULTS.json'))
    history=old+new
    proposals=read(OUT/'AGENT_PROPOSALS_AFTER_EXECUTION.json')['proposals']
    for n in history:n['recorded_wall_cost']=n.get('cost');n['cost']=1.
    t0=time.perf_counter();pop=engine.generate_population(history,n=4096,seed=26092791,round_index=4,proposals=proposals)
    incumbent=copy.deepcopy(read(SEARCH/'JOBS.json')[0]);incumbent['program_id']='incumbent-round3'
    fp=engine.fingerprint(incumbent['recipe'])
    pos=next((i for i,p in enumerate(pop) if p['fingerprint']==fp),len(pop)-1)
    pop[pos]={**incumbent,'fingerprint':fp,'objective':incumbent.get('objective','delta_score')}
    replay=[engine.replay(p,history,budget=12) for p in pop]
    selected=engine.select_jobs(pop,history,4,count=6,replay_results=replay)
    write(dest/'DEVELOPMENT_HISTORY.json',history);write(dest/'POPULATION.json',pop);write(dest/'REPLAY.json',replay);write(dest/'NEXT_JOBS_UNEXECUTED.json',selected)
    summary={'policies':len(pop),'unique_effective_fingerprints':len({p['fingerprint'] for p in pop}),
             'distinct_replay_event_sequences':len({tuple(e['node_id'] for e in r['events']) for r in replay}),
             'seconds':time.perf_counter()-t0,'new_measured_development_recipes':len(new),'history_records':len(history),
             'confirmation_records_consumed':0,'llm_proposal_batches':1,'unattended_llm_api_calls':0,
             'next_proposals':len(selected),'next_proposals_executed':False,'incumbent_included':any(p['program_id']=='incumbent-round3' for p in pop),
             'scope':'Replay of recorded outcomes, no score assigned to unseen next recipes; not evidence of general search superiority.'}
    write(dest/'SUMMARY.json',summary);print('REDREAM',summary,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['freeze','confirm','redream']);a=p.parse_args()
    {'freeze':freeze,'confirm':confirmation,'redream':redream}[a.action]()
