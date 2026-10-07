"""Finite model-driven exploration: train -> dream -> evolve policy -> redeploy.

Codex freezes the implementation once. Local learned controllers make all
post-seed structural selections without a paid API, interactive turn or LLM.
"""
from pathlib import Path
import argparse,copy,os,shutil,subprocess,sys,time
import numpy as np
import psutil
from common import ROOT,read,write,sha,block_network
from architecture import DEFAULT,critic
from search_policy import identity,proposals,dream,POLICY,diagnose

FILES=['common.py','architecture.py','search_policy.py','worker.py','driver.py','test_self_dream.py']
def prepare():
    if (ROOT/'SESSION.json').exists():raise FileExistsError('Do not replace prepared session')
    source=ROOT.parent/'context_dream_20261001';session=read(source/'SESSION.json');references=read(source/'BASELINE_IDENTITY.json')
    if sha(source/'data/dataset.npz')!=session['dataset_hash']:raise ValueError('Official training hash')
    for d in ['data','jobs','logs','results','controllers','snapshots/frozen']:(ROOT/d).mkdir(parents=True,exist_ok=True)
    for n in FILES:shutil.copy2(ROOT/n,ROOT/'snapshots/frozen'/n)
    hashes={n:sha(ROOT/'snapshots/frozen'/n) for n in FILES}
    with np.load(source/'data/dataset.npz',allow_pickle=False) as z:x,y,ids=z['X'].copy(),z['y'].copy(),z['ids'].copy()
    splits=[]
    for i,ref in enumerate(references['references']):
        fold=ref['fold'];p=source/'data/parents'/fold/'predictions.npz';m=p.with_name('metadata.json')
        if sha(p)!=ref['prediction_sha256'] or sha(m)!=ref['metadata_sha256']:raise ValueError('Parent identity mismatch')
        with np.load(p,allow_pickle=False) as z:
            a,b,tr,va=[z[k].copy() for k in ('selection_train_idx','selection_valid_idx','train_idx','valid_idx')];parent=z['valid_pred'].copy()
        order=np.random.default_rng(12001+i).permutation(a);cut=int(.8*len(a));fitidx,searchidx=order[:cut],order[cut:]
        search=ROOT/'data'/f'{fold}_search.npz'
        np.savez_compressed(search,fit_x=x[fitidx],fit_y=y[fitidx,1],fit_ids=ids[fitidx],
          query_x=x[searchidx],query_y=y[searchidx,1],query_ids=ids[searchidx])
        # Controller has no path to this final/audit input in its job or API.
        final=ROOT/'data'/f'{fold}_final.npz'
        np.savez_compressed(final,X=x,y=y,ids=ids,selection_train_idx=a,selection_valid_idx=b,train_idx=tr,valid_idx=va,parent=parent)
        splits.append({'fold':fold,'search_data':str(search),'search_sha256':sha(search),'final_data':str(final),'final_sha256':sha(final),
           'search_fit_rows':len(fitidx),'search_query_rows':len(searchidx),'audit_rows':len(b),'outer_rows':len(va),
           'parent_sha256':ref['prediction_sha256'],'parent_recipe_hash':ref['recipe_sha256'],
           'audit_not_seen_by_autonomous_policy':True})
    write(ROOT/'SESSION.json',{'sources':hashes,'official_training_source_hashes':session['official_training_source_hashes'],
      'dataset_sha256':session['dataset_hash'],'folds':splits,'search_seed':20261001,'rounds':2,'graphs_per_round':4,
      'no_external_weights_or_data':True,'no_RL':True,'no_official_reward':True,'no_competition_test_or_upload':True,
      'policy_scope':'learned Bayesian surrogate + observed-tree replay + bounded compositional architecture grammar',
      'model_self_research_scope':'generates/selects structural mutations, updates learned policy from real nested-search feedback',
      'free_source_code_editing':False,'independent_worlds':False,'old_development_rows_reused':True})
    write(ROOT/'BASELINE_IDENTITY.json',references)
    print('Prepared isolated official-only nested search and frozen source',flush=True)

def batch(jobs):
    active={}
    try:return _batch(jobs,active)
    finally:
        for p,h in active.values():
            if p.poll() is None:p.terminate()
            try:p.wait(timeout=5)
            except subprocess.TimeoutExpired:p.kill();p.wait(timeout=5)
            h.close()

def _batch(jobs,active):
    queue=[];start=time.monotonic();peak=0
    for j in jobs:
        path=ROOT/'jobs'/f"{j['id']}.json"
        if path.exists():
            if read(path)!=j:raise ValueError('Immutable job changed')
        else:write(path,j)
        out=ROOT/'results'/j['id']
        if (out/'FAILED.json').exists():raise RuntimeError('Invalid prior job requires audited repair')
        if not (out/'RESULT.json').exists():queue.append((j,path))
    while queue or active:
        for name,(p,h) in list(active.items()):
            rc=p.poll()
            if rc is not None:
                h.close();del active[name]
                if rc!=0:raise RuntimeError('Worker failed: '+name)
                print('completed '+name,flush=True)
        if time.monotonic()-start>1800 or (ROOT/'STOP').exists():
            for p,_ in active.values():p.terminate()
            raise TimeoutError('Finite batch ended')
        free=psutil.virtual_memory().available/2**30;cpu=psutil.cpu_percent(interval=.2)
        if queue and free>3.5 and cpu<88 and len(active)<max(1,(psutil.cpu_count(logical=False) or 4)-2):
            j,path=queue.pop(0);h=(ROOT/'logs'/f"{j['id']}.log").open('w',encoding='utf-8')
            p=subprocess.Popen([sys.executable,'-X','utf8','-B',str(ROOT/'snapshots/frozen/worker.py'),'--job',str(path)],
              stdout=h,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
            active[j['id']]=(p,h);peak=max(peak,len(active));print(f"started {j['id']} pid={p.pid} freeGB={free:.2f}",flush=True)
        write(ROOT/'LIVE.json',{'running':{n:p.pid for n,(p,_) in active.items()},'queued':len(queue),'free_gb':free,
          'cpu_percent':cpu,'peak_parallel':peak,'seconds':time.monotonic()-start})
        time.sleep(.6)
    return {'peak_parallel':peak,'seconds':time.monotonic()-start,'jobs':len(jobs)}

def job(session,f,round_id,c,mode='search',role=None):
    jid=f"{f['fold']}_R{round_id}_{c['id']}" if mode=='search' else f"{f['fold']}_FINAL_{role}"
    return {'id':jid,'node_id':c['id'],'root':str(ROOT),'mode':mode,'round':round_id,'fold':f['fold'],
      'seed':session['search_seed'],'graph':c['graph'],'parent':c.get('parent'),'edits':c.get('edits',[]),
      'data':f['search_data'] if mode=='search' else f['final_data'],
      'data_sha256':f['search_sha256'] if mode=='search' else f['final_sha256'],
      'sources':session['sources'],'role':role,'parent_recipe_hash':f['parent_recipe_hash']}

def seed_graphs():
    graphs=[dict(DEFAULT),dict(DEFAULT,trunk='product',interaction='pair'),
      dict(DEFAULT,trunk='attention',pc=True),dict(DEFAULT,trunk='product',interaction='pair',context='library')]
    return [{'id':identity(g),'graph':g,'parent':None,'edits':[],'edit_signature':[],'origin':'human-frozen starting graph'} for g in graphs]

def warm_history(fold,partition_sha):
    """Import real nested-search outcomes only; never read previous outer scores."""
    old=ROOT.parent/'self_dream_20261001';s=read(old/'SESSION.json')
    f=next(f for f in s['folds'] if f['fold']==fold)
    if sha(f['search_data'])!=partition_sha:raise ValueError('Warm history partition mismatch')
    tree=read(old/'controllers'/f'{fold}_TREE.json');mapping={}
    for n in tree:mapping[n['id']]=identity(dict(n['graph'],function_bank='shared'))
    for n in tree:
        original=n['id'];n['graph']['function_bank']='shared';n['id']=mapping[original]
        n['parent']=None if n['parent'] is None else mapping[n['parent']];n['round']=-1
        r=read(old/'results'/n['job_id']/'RESULT.json')
        if r['mode']!='search' or r['data_sha256']!=partition_sha:raise ValueError('Cannot import nonsearch history')
        with np.load(old/'results'/n['job_id']/'prediction.npz',allow_pickle=False) as z:n['prediction']=z['prediction'].copy()
        n['imported_real_search_record']=True
    policy=read(old/'controllers'/f'{fold}_R2_DECISION.json')['policy']
    return tree,policy

def run():
    session=read(ROOT/'SESSION.json');fd=os.open(ROOT/'DRIVER.lock',os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,str(os.getpid()).encode());os.close(fd)
    histories={};policies={};chosen={};batches=[]
    for f in session['folds']:histories[f['fold']],policies[f['fold']]=warm_history(f['fold'],f['search_sha256'])
    try:
        block_network()
        for n,h in session['sources'].items():
            if sha(ROOT/'snapshots/frozen'/n)!=h or sha(ROOT/n)!=h:raise ValueError('Frozen controller/source changed')
        for round_id in range(2):
            jobs=[];proposal_maps={}
            for i,f in enumerate(session['folds']):
                fold=f['fold'];hist=histories[fold]
                policies[fold],replay=dream(hist,policies[fold],18000+i+round_id*10)
                cs,decision=proposals(hist,policies[fold],round_id,19000+i+round_id*10)
                write(ROOT/'controllers'/f'{fold}_R{round_id}_DREAM.json',replay)
                write(ROOT/'controllers'/f'{fold}_R{round_id}_DECISION.json',decision)
                proposal_maps[fold]={c['id']:c for c in cs}
                jobs += [job(session,f,round_id,c) for c in cs]
            batches.append(batch(jobs))
            for f in session['folds']:
                fold=f['fold'];hist=histories[fold]
                with np.load(f['search_data'],allow_pickle=False) as z:qy=z['query_y'].copy()
                for j in [j for j in jobs if j['fold']==fold]:
                    r=read(ROOT/'results'/j['id']/'RESULT.json');c=proposal_maps[fold][r['node_id']]
                    with np.load(ROOT/'results'/j['id']/'prediction.npz',allow_pickle=False) as z:pred=z['prediction'].copy()
                    parent=next((h for h in hist if h['id']==r['parent']),None)
                    node={'id':r['node_id'],'parent':r['parent'],'graph':r['graph'],'round':round_id,'status':'completed',
                      'search_wmape':r['search_wmape'],'fit_wmape':r['fit_wmape'],'gap':r['gap'],'seconds':r['elapsed_seconds'],
                      'prediction':pred,'edits':r['edits'],'edit_signature':c.get('edit_signature',[]),'job_id':j['id'],'selected_steps':r['selected_steps']}
                    node.update(diagnose(node,parent,pred,qy));hist.append(node)
                public=[{k:v for k,v in h.items() if k!='prediction'} for h in hist]
                write(ROOT/'controllers'/f'{fold}_TREE.json',public)
            print(f'feedback ingested, round={round_id}, learned controllers will choose the next structural batch',flush=True)
        # Each fold independently freezes one graph on search data. No outer metric can change this choice.
        finaljobs=[]
        for f in session['folds']:
            fold=f['fold'];winner=min(histories[fold],key=lambda h:h['search_wmape']);chosen[fold]={k:v for k,v in winner.items() if k!='prediction'}
            controls=[('autonomous',winner),('product_control',seed_graphs()[1])]
            for role,c in controls:finaljobs.append(job(session,f,3,c,'final',role))
        write(ROOT/'FROZEN_CANDIDATES.json',{'selection_source':'nested search subset only','choices':chosen,
          'no_audit_or_outer_feedback_at_freeze':True,'all_final_jobs':finaljobs})
        batches.append(batch(finaljobs))
        finals=[read(ROOT/'results'/j['id']/'RESULT.json') for j in finaljobs]
        report={'status':'FINITE_MODEL_DRIVEN_SEARCH_COMPLETED','search_evaluations':24,'warm_search_records':36,'final_evaluations':len(finals),
          'batches':batches,'local_only':True,'official_training_only':True,'no_RL_or_paid_API':True,
          'outer_never_used_by_controller':True,'old_development_folds_reused':True,'finals':finals,
          'autonomous_mean_delta_vs_matched_T2':float(np.mean([r['score_delta_vs_matched_local_T2'] for r in finals if r['role']=='autonomous'])),
          'product_control_mean_delta_vs_matched_T2':float(np.mean([r['score_delta_vs_matched_local_T2'] for r in finals if r['role']=='product_control'])),
          'submission_created':False,'deployment_parent_changed':False,
          'scope':'fold-local learned surrogate + replay-evolved bounded policy, not complete open-edit LLM Dream-RSI/RRSI'}
        write(ROOT/'REPORT.json',report);print({k:v for k,v in report.items() if k not in ('finals','batches')},flush=True)
    except Exception:
        import traceback
        write(ROOT/'DRIVER_FAILED.json',{'traceback':traceback.format_exc()});raise
    finally:(ROOT/'DRIVER.lock').unlink(missing_ok=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','run']);args=p.parse_args()
    prepare() if args.mode=='prepare' else run()
