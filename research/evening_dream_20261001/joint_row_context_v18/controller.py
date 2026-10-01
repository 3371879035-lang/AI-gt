"""Joint labeled-row topology selected by actual inner feedback and tree replay."""
import argparse,os,shutil,traceback
from pathlib import Path
from datetime import datetime
import numpy as np
from common import ROOT,read,write,sha
from resource_runner import batch,identity,alive,expired
from joint_row_model import DEFAULT
from policy_program import BASE,identity as gid,evolve,propose

SEARCH=Path('D:\\AI+钢铁\\research\\afternoon_dream_20261001\\hierarchical_posterior_v11')

def seeds():
    return [dict(DEFAULT),dict(DEFAULT,row_program='query_only'),dict(DEFAULT,family='joint_attention'),dict(DEFAULT,target='time')]

def prepare():
    if (ROOT/'SESSION.json').exists():raise FileExistsError('Immutable sensitivity search')
    prior=ROOT.parent/'support_adaptation_v17';cache=ROOT.parent/'channel_signature_cache_v15'
    old=read(prior/'SESSION.json');ready=read(cache/'READY.json');cs=read(cache/'SESSION.json')
    if ready['status']!='INNER_CHANNEL_SIGNATURE_READY' or sha(cache/'SESSION.json')!=ready['source_cache_sha256']:raise ValueError('Cache prerequisite changed')
    jobs={j['id']:j for j in cs['jobs']};folds=[]
    for f in ready['folds']:
        fold=f['fold']
        if sha(f['data'])!=f['data_sha256']:raise ValueError('Cached sensitivity input changed')
        source=next(x for x in old['folds'] if x['fold']==fold)
        cached=next(x for x in cs['folds'] if x['fold']==fold)
        with np.load(f['data'],allow_pickle=False) as z:
            for e in range(3):
                eq=z[f'e{e}_query_ids']
                for jid in cached['records'][f'e{e}_memory']:
                    j=jobs[jid]['original']
                    if sha(j['data'])!=j['data_sha256']:raise ValueError('Nested teacher source changed')
                    with np.load(j['data'],allow_pickle=False) as teacher:
                        if np.intersect1d(eq,teacher['fit_ids']).size or np.intersect1d(eq,teacher['query_ids']).size:raise ValueError('Nested teacher leaked episode query')
        folds.append(dict(fold=fold,data=f['data'],data_sha256=f['data_sha256'],reference_owner=source['reference_owner'],reference_wmape=source['reference_wmape'],policy_initial_history=str(prior/'controllers'/f'{fold}_TREE.json'),policy_initial_history_sha256=sha(prior/'controllers'/f'{fold}_TREE.json')))
    sources={p.name:sha(p) for p in ROOT.glob('*.py')};snap=ROOT/'snapshots/frozen';snap.mkdir(parents=True,exist_ok=True)
    for name in sources:shutil.copy2(ROOT/name,snap/name)
    write(ROOT/'SESSION.json',dict(folds=folds,sources=sources,seed=old['seed'],max_steps=300,max_rounds=6,official_training_source_hashes=old['official_training_source_hashes'],source_cache_manifest_sha256=sha(cache/'SESSION.json'),all_nested_queries_excluded_from_context_teacher_fits=True,local_only=True,reused_inner_development=True,outer_data_physically_absent=True,original_confirmation_not_opened=True,grammar='8 Product/Attention, residual/Time, identical-parameter query-only/joint labeled-support row topologies; no layer/seed sweep',no_outer_or_cross_fold_scores_choose_reward_reference=True))
    print('Frozen eight joint-row topologies with audited nested FIT memory',flush=True)


def run():
    fd=os.open(ROOT/'DRIVER.lock',os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd)
    write(ROOT/'DRIVER.json',{'identity':identity(os.getpid()),'started_at':datetime.now().astimezone().isoformat()})
    try:
        s=read(ROOT/'SESSION.json');histories={};programs={}
        for n,h in s['sources'].items():
            if sha(ROOT/n)!=h or sha(ROOT/'snapshots/frozen'/n)!=h:raise ValueError('Frozen source changed')
        for i,f in enumerate(s['folds']):
            fold=f['fold'];histories[fold]=[]
            if sha(f['policy_initial_history'])!=f['policy_initial_history_sha256']:raise ValueError('Actual prior discovery tree changed')
            programs[fold],audit=evolve(read(f['policy_initial_history']),dict(BASE),51001+i)
            write(ROOT/'controllers'/f'{fold}_INITIAL_REPLAY.json',audit)
        for rid in range(s['max_rounds']):
            if expired('freeze_at') or (ROOT/'STOP').exists():break
            jobs=[];pools={}
            for i,f in enumerate(s['folds']):
                fold=f['fold'];h=histories[fold]
                if rid==0:
                    cs=[{'id':gid(g),'graph':g,'parent':None,'origin':'Codex proposes label-token joint row topology after measured support-adaptation failure','edits':[]} for g in seeds()]
                    decision={'selection_owner':'Codex initializes topology and target controls; subsequent own-fold real inner feedback selects combinations and policy','proposals':cs}
                else:
                    programs[fold],audit=evolve(h,programs[fold],52001+i+rid*10)
                    write(ROOT/'controllers'/f'{fold}_R{rid}_POLICY_REPLAY.json',audit)
                    cs,decision=propose(h,programs[fold],rid,s['max_rounds'],53001+i+rid*10,slots=5)
                    if not cs:
                        p=dict(programs[fold],stop='budget',branch='diverse',root_fraction=.8)
                        cs,decision=propose(h,p,rid,s['max_rounds'],54001+i+rid*10,slots=5)
                        decision['plateau_closes_branch_not_unvisited_origins']=True
                pools[fold]={c['id']:c for c in cs};write(ROOT/'controllers'/f'{fold}_R{rid}_DECISION.json',decision)
                for c in cs:
                    jid=f'{fold}_R{rid}_{c["id"]}';jobs.append({'id':jid,'fold':fold,'node_id':c['id'],'graph':c['graph'],'parent':c['parent'],'round':rid,
                        'script':'worker.py','out':str(ROOT/'results'/jid),'data':f['data'],'data_sha256':f['data_sha256'],
                        'sources':s['sources'],'seed':s['seed'],'max_steps':s['max_steps']})
            if not jobs:break
            write(ROOT/'PHASE.json',{'phase':'joint_row_context_structural_search','round':rid,'jobs':len(jobs)});batch(jobs)
            for f in s['folds']:
                fold=f['fold'];h=histories[fold]
                for j in (j for j in jobs if j['fold']==fold):
                    out=Path(j['out']);c=pools[fold][j['node_id']]
                    if (out/'RESULT.json').exists():
                        r=read(out/'RESULT.json');node={'id':c['id'],'parent':c['parent'],'graph':c['graph'],'round':rid,'status':'completed',
                            'utility':r['nonzero_delta_vs_same_inner_stronger_history'],'actual_selected_delta':r['score_delta_vs_same_inner_stronger_history'],
                            'selected_delta_vs_T2':r['score_delta_vs_same_nested_T2'],'seconds':r['elapsed_seconds'],'mix':r['mix'],
                            'selected_steps':r['selected_steps'],'job_id':j['id'],'edits':c.get('edits',[]),'noise_floor_not_calibrated':True}
                        parent=next((n for n in h if n['id']==c['parent']),None)
                        node['gain_vs_local_structural_parent']=None if parent is None else node['utility']-parent['utility']
                        node['pruned_to_unchanged_T2']=node['mix']==0.
                    elif (out/'FAILED.json').exists():node={'id':c['id'],'parent':c['parent'],'graph':c['graph'],'round':rid,'status':'implementation_failure','seconds':0.,'job_id':j['id']}
                    else:continue
                    h.append(node)
                write(ROOT/'controllers'/f'{fold}_TREE.json',h)
            summarize(histories,'NEW_JOINT_ROW_BATCH_COMPLETED');print('Actual joint-row feedback absorbed; local model selects next topology and replay policy',flush=True)
        summarize(histories,'JOINT_ROW_CONTEXT_COMPLETED_NEEDS_SUPERVISOR')
        write(ROOT/'PHASE.json',{'phase':'awaiting_supervisor_freeze_or_new_origin'})
    except Exception:
        write(ROOT/'FAILED.json',{'traceback':traceback.format_exc()});raise
    finally:(ROOT/'DRIVER.lock').unlink(missing_ok=True)

def summarize(histories,status):
    folds={}
    for fold,h in histories.items():
        good=[n for n in h if n['status']=='completed'];w=max(good,key=lambda n:n['actual_selected_delta']) if good else None
        folds[fold]={'new_completed':len(good),'best_inner':w,'positive_vs_stronger_local_history':sum(n['actual_selected_delta']>0 for n in good)}
    write(ROOT/'REPORT.json',{'status':status,'folds':folds,'local_only':True,'reused_inner_development':True,
        'outer_evaluations':0,'original_confirmation_not_opened':True,'official_reward_used':False,'submission_created':False,
        'bounded_structural_and_policy_grammar':True,'previous_feedback_used_only_for_Codex_mechanism_diagnosis_not_policy_reward':True})

def snapshot():
    d=read(ROOT/'DRIVER.json') if (ROOT/'DRIVER.json').exists() else None
    print(__import__('json').dumps({'time':datetime.now().astimezone().isoformat(),'driver':d,'driver_alive':bool(d and alive(d['identity'])),
        'phase':read(ROOT/'PHASE.json') if (ROOT/'PHASE.json').exists() else None,
        'live':read(ROOT/'LIVE.json') if (ROOT/'LIVE.json').exists() else None,
        'completed':len(list((ROOT/'results').glob('*/RESULT.json'))),'failures':[str(p) for p in (ROOT/'results').glob('*/FAILED.json')],
        'driver_failure':read(ROOT/'FAILED.json') if (ROOT/'FAILED.json').exists() else None,
        'report':read(ROOT/'REPORT.json') if (ROOT/'REPORT.json').exists() else None},ensure_ascii=False,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','run','snapshot']);a=p.parse_args();{'prepare':prepare,'run':run,'snapshot':snapshot}[a.mode]()
