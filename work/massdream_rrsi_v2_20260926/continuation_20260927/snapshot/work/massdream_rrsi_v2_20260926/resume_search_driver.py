"""One measured continuation cycle. LLM-authored proposals are plain JSON.

4096 typed program variants are NOT 4096 LLM calls. Replay budget is measured in
recipe evaluations (one recipe = the same three folds), with recorded wall cost
reported separately. It does not pretend an unexecuted recipe has a known score.
"""
from __future__ import annotations
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import json,sys,hashlib,time,argparse,copy
from pathlib import Path
from collections import Counter
from datetime import datetime,timezone
import numpy as np
import engine_calibration as engine
from calibration_experiment import HERE,REPO,CHAMPION,OUT,read,write,sha,read_train,ALL_FEATURES,TARGETS,recovered_tasks,checked_baseline,delta,evaluate as component_evaluate
from full_teacher_round import evaluate as full_evaluate
from isolated_execution import run_jobs
import run as legacy
SEARCH=OUT/'recursive_round'


def usable_result(r):
    return r.get('status')=='completed' and all(isinstance(r.get('outcome',{}).get(k),(float,int)) and np.isfinite(r['outcome'][k]) for k in ('delta_score','delta_iron','delta_time'))


def calibration_spec(r,ident):
    return dict(id=ident,family='teacher_calibration',mode=r['calibration_mode'],coordinate=r['target'],
        penalty=r['calibration_penalty'],target_scope=r['target_scope'],mix=r['mix'],
        teacher_kind=r['teacher_kind'],teacher_seed=260927)


def budget_accounting(chosen):
    counts={k:len(v) for k,v in chosen.items()}
    if len(set(counts.values()))!=1:raise ValueError('Controllers have unequal recipe budgets')
    union=set(i for v in chosen.values() for i in v)
    return {'per_controller':counts,'unique_real_jobs':len(union),'candidate_fold_evaluations':3*len(union),
            'budget_unit':'same-three-fold recipe request; NOT equal wall time or equal primitive fit counts'}


def engine_recipe(s):
    if s['family']=='neural_residual':
        return dict(family='residual_mlp',teacher_kind='v16_components',target=s['coordinate'],representation='standard',
                    depth=s['depth'],width=s['width'],epochs=s['epochs'],ridge=s['ridge'],mix=s.get('mix',1.),target_scope=s.get('target_scope','both'))
    return dict(family='teacher_calibration',teacher_kind=s.get('teacher_kind','v16_components'),
        calibration_mode=s['mode'],calibration_penalty=s.get('penalty',0.),target=s.get('coordinate','raw'),
        representation='standard',depth=0,width=64,epochs=120,ridge=1.,mix=s.get('mix',1.),target_scope=s.get('target_scope','both'))


def pooled_result(spec):
    folders=[OUT/'jobs'/spec['id']/f for f in ('dev0','dev1','dev2')]
    rows=[read(p/'RESULT.json') for p in folders]
    if not all(usable_result(r) for r in rows):raise ValueError('Incomplete diagnostic recipe')
    d=read_train(CHAMPION/'data');ys=[];bs=[];ps=[]
    for p,r,t in zip(folders,rows,recovered_tasks()[:3]):
        a=np.load(p/'predictions.npz');b=checked_baseline(t)
        if a['valid'].tolist()!=t['valid']:raise ValueError('Fold identity changed')
        ys.append(d.iloc[t['valid']][TARGETS].to_numpy());bs.append(b['pred']);ps.append(a['pred'])
    outcome,metric=delta(np.concatenate(ys),np.concatenate(bs),np.concatenate(ps))
    return dict(id='cal:'+spec['id'],recipe=engine_recipe(spec),status='completed',historical_partial=False,
        evidence_group='same_v2_2754_history_rows',started_at=min(x['started_at'] for x in rows),
        completed_at=max(x['completed_at'] for x in rows),cost=sum(x['cost'] for x in rows),
        outcome=outcome,metrics=metric,fold_outcomes=[r['outcome'] for r in rows],parent_id=None,
        lineage_id='diagnostic:'+spec['id'],depth=0,source='measured_frozen_diagnostic_panel')


def prepare():
    if (SEARCH/'JOBS.json').exists():raise FileExistsError('Search is frozen; use execute/verify, not regenerate')
    proposals=read(OUT/'AGENT_PROPOSALS_CONTINUATION.json')['proposals']
    historical=read(HERE/'runs/cpu_v2_01/REAL_HISTORY.json')
    excluded=[]
    for panel in ('PANEL_FROZEN.json','FULL_PANEL_FROZEN.json'):
        for s in read(OUT/panel)['recipes']:
            try:
                node=pooled_result(s);engine.fingerprint(node['recipe'])
                historical.append(node)
            except ValueError as ex:
                # e.g. measured 30-epoch diagnostic lies outside the frozen 120/240/360 grammar.
                # Keep its result in the diagnostic table; do not invent a supported configuration.
                excluded.append({'id':s['id'],'reason':str(ex)})
    source=legacy.source_hashes();legacy.archive_source(SEARCH,source)
    write(SEARCH/'INPUT_HISTORY.json',historical)
    write(SEARCH/'EXCLUDED_DIAGNOSTICS.json',excluded)
    t0=time.perf_counter()
    pop=engine.generate_population(historical,n=4096,seed=26092771,round_index=3,proposals=proposals)
    # Explicit frozen incumbent is retained as a replay candidate; no inference
    # about unseen descendants is attached to its evaluation.
    incumbent=copy.deepcopy(read(HERE/'runs/cpu_v2_01/round_02/JOBS.json')[0])
    incumbent['program_id']='incumbent-recorded-r02'
    incumbent['objective']=incumbent.get('objective','delta_score')
    if engine.fingerprint(incumbent['recipe']) not in {p['fingerprint'] for p in pop}:
        pop[-1]=dict(incumbent,fingerprint=engine.fingerprint(incumbent['recipe']))
    else:
        k=next(i for i,p in enumerate(pop) if p['fingerprint']==engine.fingerprint(incumbent['recipe']))
        pop[k]=dict(incumbent,fingerprint=engine.fingerprint(incumbent['recipe']))
    replay_history=copy.deepcopy(historical)
    for n in replay_history:
        n['recorded_wall_cost']=n.get('cost');n['cost']=1.0
    replayed=[engine.replay(p,replay_history,budget=12) for p in pop]
    chosen=engine.select_jobs(pop,historical,3,count=6,replay_results=replayed)
    seen={engine.fingerprint(n['recipe']) for n in historical if n.get('status')=='completed'}
    # Fixed proposer: exact six prewritten recipes; selection does not see their new outcomes.
    fixed=[dict(recipe=p['recipe'],island=p['island'],program_id=p['id'],operations=[{'op':'EXACT_LLM_PROPOSAL'}]) for p in proposals[:6]]
    # Round-robin: first still-new legal program per island, no replay score sorting.
    rr=[];fps=set();counts=Counter()
    for island in engine.ISLANDS:
        candidates=[p for p in pop if p.get('island')==island and p['fingerprint'] not in seen|fps and engine.screen_program(p)['accepted'] and engine.capacity_status(p,historical)['eligible'] and counts[p['recipe']['family']]<2]
        if not candidates:raise RuntimeError('Round-robin island has no legal job')
        p=min(candidates,key=lambda p:p['program_id']);rr.append(p);fps.add(p['fingerprint']);counts[p['recipe']['family']]+=1
    all_jobs={};members={}
    for name,items in [('massdream',chosen),('fixed',fixed),('round_robin',rr)]:
        members[name]=[]
        for p in items:
            r=p['recipe'];fp=engine.fingerprint(r);ident='search_'+fp[:14]
            job=dict(p,id=ident,recipe=r,seed=260927,status='queued',fingerprint=fp)
            all_jobs.setdefault(ident,job);members[name].append(ident)
    account=budget_accounting(members)
    if any(len(v)!=6 for v in members.values()):raise RuntimeError('Incomplete six-island comparison')
    traces={tuple(event['node_id'] for event in r.get('events',[])) for r in replayed}
    # Engine version may use 'trace' rather than events; exact record schema is saved.
    if all(not x for x in traces):
        traces={json.dumps({k:v for k,v in r.items() if k not in ('program_id','proposal_id','proposal_fingerprint','proposal_outcome','unseen_proposal_outcome','matched_recipe_outcome')},sort_keys=True) for r in replayed}
    write(SEARCH/'POPULATION.json',pop);write(SEARCH/'REPLAY.json',replayed)
    write(SEARCH/'CONTROLLERS.json',members);write(SEARCH/'JOBS.json',list(all_jobs.values()))
    write(SEARCH/'PROTOCOL.json',{'frozen_at':datetime.now(timezone.utc).isoformat(),'source_hashes':source,'accounting':account,
        'programs':len(pop),'unique_effective_fingerprints':len({p['fingerprint'] for p in pop}),
        'distinct_replay_behaviors':len(traces),'replay_seconds':time.perf_counter()-t0,
        'replay_budget_unit':'12 known-cost recipe requests; original wall cost separately saved',
        'llm_proposal_batches_this_stage':1,'llm_calls_not_equal_program_variants':True,
        'incumbent_explicitly_present':any(p['program_id']=='incumbent-recorded-r02' for p in pop),
        'model_result_used_for_proposal':'only completed development history; no final confirmation labels',
        'champion_pointer_sha256':sha(REPO/'CURRENT_BEST.json')})
    print('PREPARED',account,'distinct replay',len(traces),'seconds',round(time.perf_counter()-t0,2),flush=True)


def worker(ident):
    protocol=read(SEARCH/'PROTOCOL.json')
    if legacy.source_hashes()!=protocol['source_hashes']:raise ValueError('Frozen source mismatch')
    j=next(x for x in read(SEARCH/'JOBS.json') if x['id']==ident);r=j['recipe']
    if r['family']=='teacher_calibration':
        spec=calibration_spec(r,ident)
        evaluator=full_evaluate if r['teacher_kind']=='v20y_full' else component_evaluate
        rows=[evaluator(spec,f) for f in ('dev0','dev1','dev2')]
        if not all(usable_result(x) for x in rows):raise RuntimeError('Failed calibration job')
        combined=pooled_result(spec)
        result={**j,**combined,'id':ident,'parent_id':j.get('parent_id'),'lineage_id':j.get('lineage_id',ident),'depth':j.get('depth',0)}
    else:
        result=legacy.fit_job(j,recovered_tasks()[:3],SEARCH,protocol['source_hashes'])
    write(SEARCH/'complete'/f'{ident}.json',result)
    if result['status']!='completed':raise SystemExit(2)


def execute():
    protocol=read(SEARCH/'PROTOCOL.json');jobs=read(SEARCH/'JOBS.json')
    pending=[]
    for j in jobs:
        if (SEARCH/'complete'/f'{j["id"]}.json').exists():continue
        pending.append({'id':j['id'],'argv':[sys.executable,'-u',str(HERE/'resume_search_driver.py'),'worker','--id',j['id']]})
    if pending:
        attempt=1
        while (SEARCH/f'execution_{attempt}').exists():attempt+=1
        run_jobs(pending,HERE,SEARCH/f'execution_{attempt}',max_workers=2,timeout_seconds=600)
    results=[]
    for j in jobs:
        p=SEARCH/'complete'/f'{j["id"]}.json'
        results.append(read(p) if p.exists() else {**j,'status':'unknown_unfinished','outcome':None})
    write(SEARCH/'RESULTS.json',results)
    report={}
    for c,ids in read(SEARCH/'CONTROLLERS.json').items():
        rs=[r for r in results if r['id'] in ids];ok=[r for r in rs if usable_result(r)]
        report[c]={'requested':len(ids),'completed':len(ok),'best':max((r['outcome']['delta_score'] for r in ok),default=None),'positive':sum(r['outcome']['delta_score']>0 for r in ok),'measured_cost':sum(r.get('cost',0.) for r in ok)}
    write(SEARCH/'CONTROLLER_RESULTS.json',report)
    if sha(REPO/'CURRENT_BEST.json')!=protocol['champion_pointer_sha256']:raise RuntimeError('Champion modified')
    print('CONTROLLERS',report,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','execute','worker']);p.add_argument('--id');a=p.parse_args()
    if a.command=='prepare':prepare()
    elif a.command=='execute':execute()
    else:worker(a.id)
