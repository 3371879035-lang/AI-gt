"""Paired structural expansion chosen from actual fold-local inner feedback."""
import argparse,os,shutil,traceback
from datetime import datetime
from pathlib import Path
import numpy as np
from common import ROOT,read,write,sha
from resource_runner import batch,identity,alive,expired
from paired_model import DEFAULT,fit
from policy_program import BASE,identity as gid,evolve,propose

SEARCH=ROOT.parent

def starting():
    return [dict(DEFAULT),dict(DEFAULT,head='finite_size'),
      dict(DEFAULT,input='teacher_level',supervision='paired_consistency'),
      dict(DEFAULT,input='teacher_level',supervision='paired_mean'),
      dict(DEFAULT,family='attention',head='finite_size',input='teacher_level',supervision='paired_consistency',pc=False),
      dict(DEFAULT,family='attention',input='teacher_level',supervision='paired_robust')]

def warm(fold):
    old=read(SEARCH/'controllers'/f'{fold}_TREE.json');eligible=[n for n in old if n['graph']['family'] in ('product','attention') and n['graph']['input']=='expert_contrast' and n['graph']['curriculum']=='multi_fit' and n['status']=='completed']
    mapped={n['id']:gid(dict(DEFAULT,family=n['graph']['family'],head=n['graph']['head'],pc=n['graph']['pc'])) for n in eligible}
    rows=[]
    for n in eligible:
        g=dict(DEFAULT,family=n['graph']['family'],head=n['graph']['head'],pc=n['graph']['pc'])
        rows.append(dict(n,id=mapped[n['id']],parent=mapped.get(n['parent']),graph=g,round=-1,
                         origin='actual previous identical independent multi-fit recipe',source_job=n['job_id'],
                         source_graph=n['graph'],source_parent=n['parent'],legacy_edge_outside_representable_subtree=n['parent'] not in mapped if n['parent'] else False))
    return rows,old

def prepare():
    if (ROOT/'SESSION.json').exists():raise FileExistsError('Frozen new version already exists')
    s=read(SEARCH/'TEACHERS_READY.json');folds=[]
    for f in s['folds']:
        inp=Path(f['data']);fields=('fit_x','fit_y','fit_parent','fit_parts','fit_ids','fit_sizes','aug_x','aug_y','aug_parent','aug_parts','aug_ids','aug_sizes','query_x','query_y','query_parent','query_parts','query_ids')
        if sha(inp)!=f['data_sha256']:raise ValueError('Lawful teacher data changed')
        with np.load(inp,allow_pickle=False) as z:d={k:z[k].copy() for k in fields}
        dst=ROOT/'data'/f"{f['fold']}_paired_inner.npz";dst.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(dst,**d)
        # Same mathematical independent recipe must reproduce real prior output,
        # not just an artificial test fixture, before importing its measurements.
        h,old=warm(f['fold']);control=next(n for n in h if n['graph']==DEFAULT)
        model,result=fit(DEFAULT,d,s['seed'],s['max_steps'])
        with np.load(SEARCH/'results'/control['source_job']/'prediction.npz',allow_pickle=False) as z:oldpred=z['prediction'].copy()
        pred=model.predict(d['query_x'],d['query_parent'],d['query_parts'],d['query_ids'])
        if not np.array_equal(pred,oldpred):raise ValueError('Actual historical independent control drift')
        write(ROOT/'controllers'/f"{f['fold']}_CONTROL_MATCH.json",{'source_job':control['source_job'],'actual_max_abs_drift':float(np.max(np.abs(pred-oldpred))),
                       'same_selected_steps':result['selected_steps']==control['selected_steps'],'same_selected_mix':result['mix']==control['mix'],
                       'no_new_outer_information':True})
        folds.append({'fold':f['fold'],'data':str(dst),'data_sha256':sha(dst),'source_data_sha256':f['data_sha256']})
    sources={p.name:sha(p) for p in ROOT.glob('*.py')};snap=ROOT/'snapshots/frozen';snap.mkdir(parents=True,exist_ok=True)
    for n in sources:shutil.copy2(ROOT/n,snap/n)
    write(ROOT/'SESSION.json',{'folds':folds,'sources':sources,'seed':s['seed'],'max_steps':s['max_steps'],'max_rounds':10,
                              'official_training_source_hashes':s['official_training_source_hashes'],'local_only':True,
                              'outer_data_physically_absent':True,'original_confirmation_not_opened':True,
                              'batch_exposure_control':'paired_mean separately controls 3-view sampling; paired_consistency and paired_robust change the supervision mechanism'})
    print('Prepared paired mechanisms, analytical finite-size heads and three exact historical controls',flush=True)

def execute():
    fd=os.open(ROOT/'DRIVER.lock',os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd)
    write(ROOT/'DRIVER.json',{'identity':identity(os.getpid()),'started_at':datetime.now().astimezone().isoformat()})
    try:
        s=read(ROOT/'SESSION.json');histories={};programs={}
        for n,h in s['sources'].items():
            if sha(ROOT/n)!=h or sha(ROOT/'snapshots/frozen'/n)!=h:raise ValueError('Frozen version changed')
        for i,f in enumerate(s['folds']):
            fold=f['fold'];histories[fold],old=warm(fold)
            programs[fold],audit=evolve(old,dict(BASE),41001+i)
            write(ROOT/'controllers'/f'{fold}_INITIAL_REPLAY.json',audit)
        for rid in range(s['max_rounds']):
            if expired('freeze_at') or (ROOT/'STOP').exists():break
            jobs=[];pools={}
            for i,f in enumerate(s['folds']):
                fold=f['fold'];h=histories[fold];seen={n['id'] for n in h}
                if rid==0:
                    cs=[{'id':gid(g),'graph':g,'parent':None,'origin':'Codex new supervision/decomposition primitive','edits':[]} for g in starting() if gid(g) not in seen]
                    decision={'selection_owner':'Codex initializes new primitive mechanisms; old matching controls imported with real evidence','proposals':cs}
                else:
                    programs[fold],audit=evolve(h,programs[fold],42001+i+rid*10)
                    write(ROOT/'controllers'/f'{fold}_R{rid}_POLICY_REPLAY.json',audit)
                    cs,decision=propose(h,programs[fold],rid,s['max_rounds'],43001+i+rid*10,slots=5)
                    if not cs:
                        p=dict(programs[fold],stop='budget',branch='diverse',root_fraction=.8)
                        cs,decision=propose(h,p,rid,s['max_rounds'],44001+i+rid*10,slots=5)
                        decision['plateau_closes_branch_and_restarts_unvisited_origin']=True
                pools[fold]={c['id']:c for c in cs};write(ROOT/'controllers'/f'{fold}_R{rid}_DECISION.json',decision)
                for c in cs:
                    jid=f'{fold}_R{rid}_{c["id"]}'
                    jobs.append({'id':jid,'fold':fold,'node_id':c['id'],'graph':c['graph'],'parent':c['parent'],'round':rid,
                                 'script':'worker.py','out':str(ROOT/'results'/jid),'data':f['data'],'data_sha256':f['data_sha256'],
                                 'sources':s['sources'],'seed':s['seed'],'max_steps':s['max_steps']})
            if not jobs:break
            write(ROOT/'PHASE.json',{'phase':'paired_structural_search','round':rid,'jobs':len(jobs)});batch(jobs)
            for f in s['folds']:
                fold=f['fold'];h=histories[fold]
                for j in (j for j in jobs if j['fold']==fold):
                    out=Path(j['out']);c=pools[fold][j['node_id']]
                    if (out/'RESULT.json').exists():
                        r=read(out/'RESULT.json');node={'id':c['id'],'parent':c['parent'],'graph':c['graph'],'round':rid,
                             'status':'completed','utility':r['nonzero_delta_vs_same_nested_T2'],'actual_selected_delta':r['score_delta_vs_same_nested_T2'],
                             'seconds':r['elapsed_seconds'],'mix':r['mix'],'selected_steps':r['selected_steps'],'job_id':j['id'],'edits':c.get('edits',[])}
                        p=next((n for n in h if n['id']==c['parent']),None)
                        node['gain_vs_local_structural_parent']=None if p is None else node['utility']-p['utility']
                        node['pruned_to_unchanged_T2']=node['mix']==0.;node['noise_floor_not_calibrated']=True
                    elif (out/'FAILED.json').exists():node={'id':c['id'],'parent':c['parent'],'graph':c['graph'],'round':rid,'status':'implementation_failure','seconds':0.,'job_id':j['id']}
                    else:continue
                    h.append(node)
                write(ROOT/'controllers'/f'{fold}_TREE.json',h)
            summarize(histories,'NEW_INNER_BATCH_COMPLETED')
            print('Paired/finite-size feedback absorbed; local model chooses next branch/policy',flush=True)
        summarize(histories,'PAIRED_SIZE_SEARCH_COMPLETED_NEEDS_FROZEN_CHECK')
        write(ROOT/'PHASE.json',{'phase':'awaiting_supervisor_frozen_verification_or_new_source_mechanism'})
    except Exception:write(ROOT/'FAILED.json',{'traceback':traceback.format_exc()});raise
    finally:(ROOT/'DRIVER.lock').unlink(missing_ok=True)

def summarize(histories,status):
    folds={}
    for fold,h in histories.items():
        good=[n for n in h if n['status']=='completed'];control=next(n for n in good if n['graph']==DEFAULT);w=max(good,key=lambda n:n['actual_selected_delta'])
        folds[fold]={'new_completed':sum(n['round']>=0 for n in good),'reused_real_independent_recipes':sum(n['round']<0 for n in good),
                     'best_inner':w,'matched_multi_fit_control':control,'best_inner_delta_vs_same_local_control':w['actual_selected_delta']-control['actual_selected_delta']}
    write(ROOT/'REPORT.json',{'status':status,'folds':folds,'local_only':True,'reused_inner_development':True,
          'outer_evaluations':0,'original_confirmation_not_opened':True,'official_reward_used':False,'submission_created':False,
          'bounded_grammar_policy_search':True,'outer_validation_v1_used_for_Codex_hypothesis_not_reward':True})

def snapshot():
    d=read(ROOT/'DRIVER.json') if (ROOT/'DRIVER.json').exists() else None
    print(__import__('json').dumps({'time':datetime.now().astimezone().isoformat(),'driver_alive':bool(d and alive(d['identity'])),'driver':d,
         'phase':read(ROOT/'PHASE.json') if (ROOT/'PHASE.json').exists() else None,'live':read(ROOT/'LIVE.json') if (ROOT/'LIVE.json').exists() else None,
         'completed':len(list((ROOT/'results').glob('*/RESULT.json'))),'failures':[str(p) for p in (ROOT/'results').glob('*/FAILED.json')],
         'report':read(ROOT/'REPORT.json') if (ROOT/'REPORT.json').exists() else None},ensure_ascii=False,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','run','snapshot']);a=p.parse_args();{'prepare':prepare,'run':execute,'snapshot':snapshot}[a.mode]()
