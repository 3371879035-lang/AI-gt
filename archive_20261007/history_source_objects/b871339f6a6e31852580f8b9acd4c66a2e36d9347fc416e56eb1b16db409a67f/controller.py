"""Typed-expert origin selected by real inner-feedback surrogate and tree replay."""
import argparse,os,shutil,traceback
from pathlib import Path
from datetime import datetime
import numpy as np
from common import ROOT,read,write,sha
from resource_runner import batch,identity,alive,expired
from task_context_model import DEFAULT
from policy_program import BASE,identity as gid,evolve,propose

SEARCH=Path('D:\\AI+钢铁\\research\\afternoon_dream_20261001\\hierarchical_posterior_v11')

def seeds():
    return [dict(DEFAULT),dict(DEFAULT,schedule='none'),dict(DEFAULT,family='table_product',target='residual'),dict(DEFAULT,schedule='pretrain')]


def prepare():
    if (ROOT/'SESSION.json').exists():raise FileExistsError('Immutable function-posterior origin')
    old=read(SEARCH/'SESSION.json');report=read(SEARCH/'REPORT.json');folds=[]
    if report['status']!='HIERARCHICAL_POSTERIOR_COMPLETED_NEEDS_SUPERVISOR':raise ValueError('Prior teacher-drift search incomplete')
    from residual import wmape
    for f in old['folds']:
        fold=f['fold']
        if sha(f['data'])!=f['data_sha256']:raise ValueError('Matched inner input changed')
        with np.load(f['data'],allow_pickle=False) as z:d={k:z[k].copy() for k in z.files}
        winner=report['folds'][fold]['best_inner'];out=SEARCH/'results'/winner['job_id'];actual=read(out/'RESULT.json')
        with np.load(out/'prediction.npz',allow_pickle=False) as z:
            if not np.array_equal(z['query_ids'],d['query_ids']) or not np.array_equal(z['parent'],d['query_parent']):raise ValueError('Previous function-posterior ancestor not matched')
            d['previous_posterior_prediction']=z['prediction'].copy()
        previous_wmape=wmape(d['query_y'],d['previous_posterior_prediction'])
        if not actual['exact_model_replay'] or abs(previous_wmape-actual['search_wmape'])>1e-12:raise ValueError('Recorded ancestor metric differs from prediction')
        ancestor_wmape=wmape(d['query_y'],d['reference_prediction'])
        if previous_wmape<ancestor_wmape:d['reference_prediction']=d['previous_posterior_prediction'].copy()
        original=next(a for a in read(Path('D:\\AI+钢铁\\research\\afternoon_dream_20261001\\TEACHERS_READY.json'))['folds'] if a['fold']==fold)
        if sha(original['data'])!=original['data_sha256']:raise ValueError('Audited nested inner teacher data changed')
        with np.load(original['data'],allow_pickle=False) as z:
            if not np.array_equal(z['fit_ids'],d['fit_ids']) or not np.array_equal(z['query_ids'],d['query_ids']):raise ValueError('Nested context source identity differs')
            for k in z.files:
                if k.startswith(('e0_','e1_','e2_')) or k=='episode_count':d[k]=z[k].copy()
        audit=read(Path('D:\\AI+钢铁\\research\\afternoon_dream_20261001\\controllers')/f'{fold}_DATA_ISOLATION.json')
        if not audit['all_episode_queries_excluded_from_memory_teacher_fits']:raise ValueError('Nested episode teacher leakage')
        for k in ('fit_iron','aug_iron'):d.pop(k,None)
        inp=ROOT/'data'/f'{fold}_pair_inner.npz';inp.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(inp,**d)
        folds.append({'fold':fold,'data':str(inp),'data_sha256':sha(inp),'original_inner_data_sha256':f['data_sha256'],
            'previous_posterior_job':winner['job_id'],'previous_posterior_result_sha256':sha(out/'RESULT.json'),
            'previous_posterior_prediction_sha256':sha(out/'prediction.npz'),'nested_episode_source_sha256':original['data_sha256'],
            'nested_episode_boundary_audit_sha256':sha(Path('D:\\AI+钢铁\\research\\afternoon_dream_20261001\\controllers')/f'{fold}_DATA_ISOLATION.json'),
            'previous_inner_ancestor_owner':f['reference_owner'],'previous_ancestor_manifest_sha256':sha(SEARCH/'SESSION.json'),
            'reference_owner':'previous_posterior' if previous_wmape<ancestor_wmape else f['reference_owner'],
            'reference_wmape':min(previous_wmape,ancestor_wmape),
            'policy_initial_history':str(SEARCH/'controllers'/f'{fold}_TREE.json'),'policy_initial_history_sha256':sha(SEARCH/'controllers'/f'{fold}_TREE.json')})
    sources={p.name:sha(p) for p in ROOT.glob('*.py')};snap=ROOT/'snapshots/frozen';snap.mkdir(parents=True,exist_ok=True)
    for n in sources:shutil.copy2(ROOT/n,snap/n)
    write(ROOT/'SESSION.json',{'folds':folds,'sources':sources,'seed':old['seed'],'max_steps':300,'max_rounds':6,
        'official_training_source_hashes':old['official_training_source_hashes'],'local_only':True,'reused_inner_development':True,
        'outer_data_physically_absent':True,'original_confirmation_not_opened':True,
        'initial_mechanisms_owner':'Codex task-conditioned official FIT held-feature episodes after local context near-uniform weights and ineffective direct Time',
        'grammar':'12 task-context structures: Product/field-row Attention, direct Time vs teacher residual, none vs joint feature-completion vs FIT-feature pretrain',
        'no_outer_or_cross_fold_scores_choose_reward_reference':True})
    print('Frozen function-posterior origin against stronger actual same-fold ancestors; no outer or confirmation targets',flush=True)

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
                    cs=[{'id':gid(g),'graph':g,'parent':None,'origin':'Codex learned prior and conditional posterior innovations','edits':[]} for g in seeds()]
                    decision={'selection_owner':'Codex initializes hierarchical prior/zero control, then own real inner feedback chooses structural combinations and policy','proposals':cs}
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
            write(ROOT/'PHASE.json',{'phase':'task_context_structural_search','round':rid,'jobs':len(jobs)});batch(jobs)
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
            summarize(histories,'NEW_TASK_CONTEXT_BATCH_COMPLETED');print('Actual function-posterior feedback absorbed; local model selects next graph and replay policy',flush=True)
        summarize(histories,'TASK_CONTEXT_COMPLETED_NEEDS_SUPERVISOR')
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
