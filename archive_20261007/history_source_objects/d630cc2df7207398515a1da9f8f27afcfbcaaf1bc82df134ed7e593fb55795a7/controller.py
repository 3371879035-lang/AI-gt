"""Joint roles: Codex adds source mechanisms; local model owns later choices."""
import time
from pathlib import Path
import numpy as np
from common import ROOT,read,write,sha,block_network
from policy_program import identity,BASE,evolve,propose,Surrogate

def starting_graphs():
    # Mechanisms, not parameter or seed alternatives. New descendants are model chosen.
    return [{'family':'ridge','input':'expert_contrast','head':'residual','pc':False},
        {'family':'product','input':'raw','head':'residual','pc':False},
        {'family':'attention','input':'expert_contrast','head':'residual','pc':True},
        {'family':'kernel','input':'expert_contrast','head':'residual','pc':False}]

def legacy_world(f):
    nodes=read(f['legacy_world']);answer=[]
    for h in nodes:
        # Only old inner-search feedback is imported; no report/outer score.
        if h.get('status')!='completed' or 'search_wmape' not in h:raise ValueError('Legacy world is not real nested-search data')
        answer.append({'id':h['id'],'parent':h['parent'],'graph':h['graph'],'status':'completed',
                       'utility':100-100*h['search_wmape'],'seconds':h['seconds']})
    return answer

def rrsi_audit(node,parent,pred,baseline,y,teacher_seconds):
    """Adapted selection, not a claim of fully calibrated paper Algorithm 2.

    Paired row bootstrap quantifies sampling sensitivity. It is not repeated-run
    evaluator noise calibration. Ineffective retained code is pruned separately.
    """
    difference=np.abs(y-baseline)-np.abs(y-pred);rng=np.random.default_rng(903)
    deltas=50*difference[rng.integers(len(y),size=(250,len(y)))].sum(1)/np.abs(y).sum()
    lo,hi=np.quantile(deltas,[.1,.9]);delta=float((hi-lo)/2)
    ds=node['utility']-(0. if parent is None else parent['utility'])
    cost=(node['seconds']+teacher_seconds)/(teacher_seconds+(parent['seconds'] if parent else 0.))-1
    paid=cost<=.25+2*max(ds,0) if ds>delta else ds-.01*cost+.001>0
    return {'gain_vs_local_parent':ds,'paired_bootstrap_interval':[float(lo),float(hi)],
        'sampling_band_halfwidth':delta,'evaluator_run_noise_calibrated':False,
        'relative_training_cost':cost,'within_noise_and_cost_admissible':bool(ds>=-delta and paid),
        'ineffective_component_pruned':node['mix']==0.,
        'deployment_adoption':False,'scope':'diagnostic regularized choice; hidden-confirmation promotion not performed'}

def explore(session,batch):
    block_network();histories={f['fold']:[] for f in session['folds']};programs={};stats=[]
    total=session['finite_rounds'];choices={};started=time.monotonic()
    for i,f in enumerate(session['folds']):
        world=legacy_world(f);programs[f['fold']],audit=evolve(world,dict(BASE),16001+i)
        write(ROOT/'controllers'/f"{f['fold']}_LEGACY_PROGRAM_DREAM.json",audit)
    for round_id in range(total):
        jobs=[];pools={}
        for i,f in enumerate(session['folds']):
            fold=f['fold'];h=histories[fold]
            if round_id==0:
                cs=[{'id':identity(g),'graph':g,'parent':None,'edits':[],'origin':'Codex independent structural seeds'} for g in starting_graphs()]
                decision={'selection_owner':'Codex initializes four genuinely different branches','proposals':cs}
            else:
                programs[fold],audit=evolve(h,programs[fold],17001+i+round_id*10)
                write(ROOT/'controllers'/f'{fold}_R{round_id}_PROGRAM_DREAM.json',audit)
                cs,decision=propose(h,programs[fold],round_id,total,18001+i+round_id*10)
            write(ROOT/'controllers'/f'{fold}_R{round_id}_DECISION.json',decision);pools[fold]={c['id']:c for c in cs}
            for c in cs:
                jid=f'{fold}_R{round_id}_{c["id"]}';jobs.append({'id':jid,'node_id':c['id'],'fold':fold,'round':round_id,
                    'graph':c['graph'],'parent':c['parent'],'script':'worker.py','out':str(ROOT/'results'/jid),
                    'data':f['residual_data'],'data_sha256':f['residual_sha256'],'sources':session['sources'],
                    'seed':session['random_seed'],'max_steps':session['max_steps']})
        if not jobs:break
        stats.append(batch(jobs))
        for f in session['folds']:
            fold=f['fold'];h=histories[fold]
            with np.load(f['residual_data'],allow_pickle=False) as z:y,baseline=z['query_y'].copy(),z['query_parent'].copy()
            teacher=read(ROOT/'teachers'/f'{fold}_teacher_query'/'RESULT.json')
            for j in [j for j in jobs if j['fold']==fold]:
                result=read(Path(j['out'])/'RESULT.json');c=pools[fold][j['node_id']]
                with np.load(Path(j['out'])/'prediction.npz',allow_pickle=False) as z:pred=z['prediction'].copy()
                # Learning uses nonzero treatment quality, so fallback to the
                # unchanged parent cannot masquerade as a successful experiment.
                node={'id':c['id'],'parent':c['parent'],'graph':c['graph'],'edits':c.get('edits',[]),'round':round_id,
                      'status':'completed','utility':result['nonzero_delta_vs_same_nested_T2'],
                      'actual_selected_delta':result['score_delta_vs_same_nested_T2'],'mix':result['mix'],
                      'seconds':result['elapsed_seconds'],'selected_steps':result['selected_steps'],'job_id':j['id']}
                parent=next((n for n in h if n['id']==c['parent']),None)
                node['regularization']=rrsi_audit(node,parent,pred,baseline,y,teacher['elapsed_seconds']);h.append(node)
            write(ROOT/'controllers'/f'{fold}_TREE.json',h)
        print(f'Round {round_id} feedback ingested; local models choose new structures and policy control flow next',flush=True)
    for f in session['folds']:
        h=histories[f['fold']];winner=max(h,key=lambda n:n['actual_selected_delta']);choices[f['fold']]=winner
    # Inner victories alone never create or promote a competition artifact.
    report={'status':'NESTED_T2_RESIDUAL_SEARCH_COMPLETED','local_only':True,'folds':choices,
        'search_jobs':sum(s['jobs'] for s in stats),'search_batches':stats,'cold_teacher_jobs':len(session['teacher_jobs']),
        'autonomous_structural_selection_after_seed':True,'evolved_control_flow':True,
        'outer_or_confirmation_evaluations':0,'reused_development_partitions':True,'fresh_holdout_claim':False,
        'official_score_used':False,'submission_created':False,'deployment_parent_changed':False,
        'scope':'bounded model-generated structure + branching/batching/stopping DSL; not full open-edit paper system',
        'history_noise_floor_calibrated':False,'elapsed_seconds':time.monotonic()-started,
        'inner_gain_mean':float(np.mean([n['actual_selected_delta'] for n in choices.values()])),
        'nonzero_winners':sum(n['mix']>0 for n in choices.values()),
        'next_gate':'freeze candidate and evaluate against matched local T2 on original selection/outer boundaries; not leaderboard'}
    write(ROOT/'REPORT.json',report);write(ROOT/'FROZEN_INNER_CHOICES.json',choices)
    print({k:v for k,v in report.items() if k not in ('folds','search_batches')},flush=True)
