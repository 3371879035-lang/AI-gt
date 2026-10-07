"""Deadline-bounded dynamic parallel execution and real-feedback exploration."""
import argparse,os,sys,time,subprocess,shutil,traceback
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
import psutil
from sklearn.model_selection import KFold
from common import ROOT,read,write,sha,disjoint

def expired(name='stop_at'):
    value=read(ROOT/'SETTINGS.json').get(name)
    return value is not None and datetime.now(timezone.utc)>=datetime.fromisoformat(value)

def identity(pid):
    p=psutil.Process(pid)
    return {'pid':pid,'created':p.create_time(),'exe':p.exe(),'cmdline':p.cmdline()}

def alive(record):
    try:return identity(record['pid'])==record
    except (psutil.NoSuchProcess,psutil.AccessDenied):return False

def prepare():
    if (ROOT/'SESSION.json').exists():raise FileExistsError('Already prepared')
    previous=ROOT.parent/'self_dream_t2_20261001';old=read(previous/'TEACHERS_READY.json')
    jobs=[];folds=[]
    for i,f in enumerate(old['folds']):
        with np.load(previous/'data'/f"{f['fold']}_teacher_query.npz",allow_pickle=False) as z:
            x,y,ids,names=[z[k].copy() for k in ('fit_x','fit_y','fit_ids','names')]
        template=next(j for j in old['teacher_jobs'] if j['id']==f"{f['fold']}_teacher_query")
        lookup={s:k for k,s in enumerate(ids)};traces=[]
        def add(role,tr,va,kind,episode=None):
            disjoint(ids[tr],ids[va]);jid=f"{f['fold']}_{role}";inp=ROOT/'data'/f'{jid}.npz';inp.parent.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(inp,fit_x=x[tr],fit_y=y[tr],fit_ids=ids[tr],query_x=x[va],query_ids=ids[va],names=names)
            job=dict(template,id=jid,data=str(inp),data_sha256=sha(inp),out=str(ROOT/'teachers'/jid))
            jobs.append(job);traces.append({'job_id':jid,'kind':kind,'episode':episode,'fit_ids':ids[tr].tolist(),'query_ids':ids[va].tolist(),'fit_rows':len(tr)})
        for count in (2,5):
            for k,(tr,va) in enumerate(KFold(count,shuffle=True,random_state=21001+i+count).split(x)):
                add(f'size{count}_{k}',tr,va,'size'+str(count))
        episodes=[]
        for e,t in enumerate(t for t in f['teacher_traces'] if t['role']!='query'):
            support=np.array([lookup[s] for s in t['fit_ids']]);query=np.array([lookup[s] for s in t['query_ids']]);disjoint(support,query)
            episodes.append({'query_teacher_id':t['job_id'],'support_ids':ids[support].tolist(),'query_ids':ids[query].tolist(),'fit_rows':len(support)})
            for k,(tr,va) in enumerate(KFold(3,shuffle=True,random_state=22001+10*i+e).split(support)):
                add(f'context_e{e}_oof{k}',support[tr],support[va],'context',e)
        folds.append({'fold':f['fold'],'previous_data':f['residual_data'],'previous_data_sha256':sha(f['residual_data']),
                      'previous_world':str(previous/'controllers'/f"{f['fold']}_TREE.json"),'traces':traces,'episodes':episodes})
    frozen=ROOT/'snapshots/frozen';frozen.mkdir(parents=True,exist_ok=True)
    sources={p.name:sha(p) for p in ROOT.glob('*.py')}
    for name in sources:shutil.copy2(ROOT/name,frozen/name)
    write(ROOT/'SESSION.json',{'status':'PREPARED','sources':sources,'folds':folds,'teacher_jobs':jobs,
             'dataset_sha256':old['dataset_sha256'],'official_training_source_hashes':old['official_training_source_hashes'],
             'seed':20261001,'max_steps':300,'max_rounds':18,'outer_and_confirmation_not_in_controller':True,
             'reused_development_partitions':True,'fresh_holdout_claim':False,'local_only':True})
    print('Prepared '+str(len(jobs))+' lawful size/context teacher jobs',flush=True)

def batch(jobs):
    active={};queue=[];peak=0;start=time.monotonic()
    for j in jobs:
        path=ROOT/'jobs'/f"{j['id']}.json"
        if path.exists() and read(path)!=j:raise ValueError('Immutable job changed')
        if not path.exists():write(path,j)
        if not (Path(j['out'])/'RESULT.json').exists() and not (Path(j['out'])/'FAILED.json').exists():queue.append((j,path))
    try:
        while queue or active:
            for n,(p,h,record) in list(active.items()):
                if p.poll() is not None:
                    h.close();del active[n]
                    print('finished '+n+' exit='+str(p.returncode),flush=True)
            if expired() or (ROOT/'STOP').exists():raise TimeoutError('This session deadline/stop reached')
            free=psutil.virtual_memory().available/2**30;cpu=psutil.cpu_percent(interval=.2)
            if queue and expired('new_training_until'):
                write(ROOT/'NOT_STARTED_AT_CUTOFF.json',{'jobs':[j['id'] for j,_ in queue]});queue=[]
            if queue and free>5 and cpu<88 and len(active)<max(1,(psutil.cpu_count(logical=False) or 4)-2):
                j,path=queue.pop(0);log=ROOT/'logs'/f"{j['id']}.log";log.parent.mkdir(parents=True,exist_ok=True);h=log.open('w',encoding='utf-8')
                p=subprocess.Popen([sys.executable,'-X','utf8','-B',str(ROOT/'snapshots/frozen'/j['script']),'--job',str(path)],stdout=h,stderr=subprocess.STDOUT,
                                   creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
                active[j['id']]=(p,h,identity(p.pid));peak=max(peak,len(active));print('started '+j['id']+' pid='+str(p.pid),flush=True)
            write(ROOT/'LIVE.json',{'running':{n:r for n,(_,_,r) in active.items()},'queued':len(queue),'available_gb':free,'cpu_percent':cpu,
                                    'peak_parallel':peak,'updated_at':datetime.now().astimezone().isoformat(),'seconds':time.monotonic()-start})
            time.sleep(.5)
        return {'jobs':len(jobs),'seconds':time.monotonic()-start,'peak_parallel':peak}
    finally:
        for p,h,r in active.values():
            if p.poll() is None and alive(r):p.terminate()
            try:p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                if alive(r):p.kill();p.wait(timeout=5)
            h.close()
        write(ROOT/'LIVE.json',{'running':{},'queued':0,'updated_at':datetime.now().astimezone().isoformat(),'batch_exited':True})

def load_prediction(path):
    r=read(path/'RESULT.json')
    if r['query_targets_present'] or not r['exact_model_replay'] or sha(path/'prediction.npz')!=r['prediction_sha256']:raise ValueError('Teacher evidence invalid')
    with np.load(path/'prediction.npz',allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}

def assemble(session):
    previous=ROOT.parent/'self_dream_t2_20261001'
    for f in session['folds']:
        if sha(f['previous_data'])!=f['previous_data_sha256']:raise ValueError('Previous data changed')
        with np.load(f['previous_data'],allow_pickle=False) as z:d={k:z[k].copy() for k in z.files}
        ids=d['fit_ids'];lookup={s:k for k,s in enumerate(ids)};sizes=np.empty(len(ids))
        for ep in f['episodes']:
            rows=np.array([lookup[s] for s in ep['query_ids']]);sizes[rows]=ep['fit_rows']
        d['fit_sizes']=sizes;d['aug_x']=d['fit_x'].copy();d['aug_y']=d['fit_y'].copy();d['aug_parent']=d['fit_parent'].copy()
        d['aug_parts']=d['fit_parts'].copy();d['aug_ids']=ids.copy();d['aug_sizes']=sizes.copy()
        for kind in ('size2','size5'):
            pred=np.full(len(ids),np.nan);parts=np.full((len(ids),8),np.nan);counts=np.empty(len(ids));seen=set()
            for t in (t for t in f['traces'] if t['kind']==kind):
                z=load_prediction(ROOT/'teachers'/t['job_id']);disjoint(t['fit_ids'],t['query_ids'])
                if z['query_ids'].tolist()!=t['query_ids']:raise ValueError('Teacher ordering')
                rows=np.array([lookup[s] for s in t['query_ids']])
                if seen.intersection(rows.tolist()):raise ValueError('OOF duplication')
                seen.update(rows.tolist());pred[rows]=z['prediction'][:,1];parts[rows]=z['functions'];counts[rows]=t['fit_rows']
            if seen!=set(range(len(ids))) or not np.isfinite(pred).all():raise ValueError('Size OOF missing')
            for key,arr in [('x',d['fit_x']),('y',d['fit_y']),('parent',pred),('parts',parts),('ids',ids),('sizes',counts)]:
                d['aug_'+key]=np.concatenate([d['aug_'+key],arr])
        for e,ep in enumerate(f['episodes']):
            q=load_prediction(previous/'teachers'/ep['query_teacher_id']);qrows=np.array([lookup[s] for s in ep['query_ids']])
            memids=np.asarray(ep['support_ids']);mi={s:k for k,s in enumerate(memids)};mrows=np.array([lookup[s] for s in memids])
            memparent=np.full(len(memids),np.nan);memparts=np.full((len(memids),8),np.nan);memsizes=np.empty(len(memids));covered=set()
            for t in (t for t in f['traces'] if t['kind']=='context' and t['episode']==e):
                disjoint(t['fit_ids'],ep['query_ids']);disjoint(t['query_ids'],ep['query_ids']);disjoint(t['fit_ids'],t['query_ids'])
                z=load_prediction(ROOT/'teachers'/t['job_id']);rows=np.array([mi[s] for s in z['query_ids']])
                if covered.intersection(rows.tolist()):raise ValueError('Context OOF duplication')
                covered.update(rows.tolist());memparent[rows]=z['prediction'][:,1];memparts[rows]=z['functions'];memsizes[rows]=t['fit_rows']
            if covered!=set(range(len(memids))) or not np.isfinite(memparent).all():raise ValueError('Context incomplete')
            if q['query_ids'].tolist()!=ep['query_ids']:raise ValueError('Episode query ordering')
            for prefix,arrays in [('query',(d['fit_x'][qrows],d['fit_y'][qrows],q['prediction'][:,1],q['functions'],ids[qrows],np.full(len(qrows),ep['fit_rows']))),
                                  ('memory',(d['fit_x'][mrows],d['fit_y'][mrows],memparent,memparts,memids,memsizes))]:
                for key,arr in zip(('x','y','parent','parts','ids','sizes'),arrays):d[f'e{e}_{prefix}_{key}']=arr
        d['episode_count']=np.array(len(f['episodes']));dst=ROOT/'data'/f"{f['fold']}_adaptation.npz";np.savez_compressed(dst,**d)
        f.update(data=str(dst),data_sha256=sha(dst))
        write(ROOT/'controllers'/f"{f['fold']}_DATA_ISOLATION.json",{
            'teacher_count':len(f['traces']),'fit_rows':len(ids),'query_rows':len(d['query_ids']),
            'multi_fit_residual_rows':len(d['aug_y']),'context_episodes':len(f['episodes']),
            'all_episode_queries_excluded_from_memory_teacher_fits':True,
            'teacher_inputs_have_no_query_labels':True,'teacher_context_residuals_cross_fitted':True,
            'previous_data_sha256':f['previous_data_sha256'],'new_data_sha256':sha(dst)})
    write(ROOT/'TEACHERS_READY.json',session)

def seeds():
    from adapter import DEFAULT
    gs=[dict(DEFAULT)]
    gs.append(dict(DEFAULT,curriculum='multi_fit',input='reliability'))
    gs.append(dict(DEFAULT,curriculum='multi_fit',input='expert_contrast'))
    gs.append(dict(DEFAULT,family='attention',curriculum='multi_fit',input='reliability'))
    gs.append(dict(DEFAULT,family='context_attention'))
    gs.append(dict(DEFAULT,family='context_kernel',head='residual',pc=False))
    return gs

def explore(session):
    from policy_program import identity as gid,BASE,evolve,propose
    histories={};programs={};round_id=0
    for f in session['folds']:
        fold=f['fold'];p=ROOT/'controllers'/f'{fold}_TREE.json';histories[fold]=read(p) if p.exists() else []
        programs[fold]=dict(BASE)
    completed_round=max([h['round'] for rows in histories.values() for h in rows] or [-1])
    for round_id in range(completed_round+1,session['max_rounds']):
        if expired('freeze_at') or (ROOT/'STOP').exists():break
        jobs=[];pools={}
        for i,f in enumerate(session['folds']):
            fold=f['fold'];h=histories[fold]
            if not h:
                cs=[{'id':gid(g),'graph':g,'parent':None,'origin':'Codex structural hypothesis','edits':[]} for g in seeds()]
                decision={'selection_owner':'Codex six initial mechanisms','proposals':cs}
            else:
                programs[fold],audit=evolve(h,programs[fold],31001+i+round_id*10)
                write(ROOT/'controllers'/f'{fold}_R{round_id}_POLICY_REPLAY.json',audit)
                cs,decision=propose(h,programs[fold],round_id,session['max_rounds'],32001+i+round_id*10,slots=5)
                # A policy's plateau stop closes this branch, not the entire
                # research session: an unvisited independent origin can run.
                if not cs:
                    p=dict(programs[fold],stop='budget',branch='diverse',root_fraction=.8)
                    cs,decision=propose(h,p,round_id,session['max_rounds'],33001+i+round_id*10,slots=5)
                    decision['plateau_restarts_unvisited_origins']=True
            write(ROOT/'controllers'/f'{fold}_R{round_id}_DECISION.json',decision);pools[fold]={c['id']:c for c in cs}
            for c in cs:
                jid=f'{fold}_R{round_id}_{c["id"]}'
                jobs.append({'id':jid,'node_id':c['id'],'fold':fold,'round':round_id,'graph':c['graph'],'parent':c['parent'],
                             'script':'worker.py','out':str(ROOT/'results'/jid),'data':f['data'],'data_sha256':f['data_sha256'],
                             'sources':session['sources'],'seed':session['seed'],'max_steps':session['max_steps']})
        if not jobs:break
        write(ROOT/'PHASE.json',{'phase':'structural_search','round':round_id,'jobs':[j['id'] for j in jobs]})
        batch(jobs)
        for f in session['folds']:
            fold=f['fold'];h=histories[fold]
            for j in (j for j in jobs if j['fold']==fold):
                out=Path(j['out']);c=pools[fold][j['node_id']]
                if (out/'RESULT.json').exists():
                    r=read(out/'RESULT.json');node={'id':c['id'],'parent':c['parent'],'graph':c['graph'],'round':round_id,
                         'status':'completed','utility':r['nonzero_delta_vs_same_nested_T2'],'actual_selected_delta':r['score_delta_vs_same_nested_T2'],
                         'seconds':r['elapsed_seconds'],'mix':r['mix'],'selected_steps':r['selected_steps'],'job_id':j['id'],'edits':c.get('edits',[])}
                    parent=next((n for n in h if n['id']==c['parent']),None)
                    node['gain_vs_local_structural_parent']=None if parent is None else node['utility']-parent['utility']
                    node['retained_code_pruned_to_T2']=node['mix']==0.
                    node['noise_floor_not_calibrated']=True
                elif (out/'FAILED.json').exists():
                    node={'id':c['id'],'parent':c['parent'],'graph':c['graph'],'round':round_id,'status':'implementation_failure',
                          'seconds':0.,'job_id':j['id'],'failure_record':str(out/'FAILED.json')}
                else:continue
                h.append(node)
            write(ROOT/'controllers'/f'{fold}_TREE.json',h)
        summarize(histories,'SEARCH_BATCH_COMPLETED')
        print('New feedback ingested; model chooses next structural graph/program',flush=True)
    summarize(histories,'SEARCH_GRAMMAR_OR_FREEZE_BOUNDARY_REACHED')
    write(ROOT/'PHASE.json',{'phase':'awaiting_supervisor_new_mechanism_or_validation','training_still_allowed_until':read(ROOT/'SETTINGS.json')['new_training_until']})

def summarize(histories,status):
    from adapter import DEFAULT
    folds={}
    for fold,h in histories.items():
        successful=[n for n in h if n['status']=='completed'];w=max(successful,key=lambda n:n['actual_selected_delta']) if successful else None
        control=next((n for n in successful if n['graph']==DEFAULT),None)
        delta=None if control is None or w is None else w['actual_selected_delta']-control['actual_selected_delta']
        old=read(ROOT.parent/'self_dream_t2_20261001'/'controllers'/f'{fold}_TREE.json')
        legacy=next((n for n in old if n['graph']=={k:v for k,v in DEFAULT.items() if k!='curriculum'}),None)
        drift=None if control is None or legacy is None else control['actual_selected_delta']-legacy['actual_selected_delta']
        folds[fold]={'jobs':len(h),'best_inner':w,'positive_treatments':sum(n['utility']>0 for n in successful),
                     'repeated_Product_PC_control':control,'best_delta_vs_matched_local_Product_PC':delta,
                     'control_delta_drift_vs_actual_local_history':drift}
    write(ROOT/'REPORT.json',{'status':status,'folds':folds,'local_only':True,'fresh_holdout_claim':False,'official_score_used':False,
                             'submission_created':False,'deployment_parent_changed':False,'bounded_graph_and_policy_DSL_not_free_source_synthesis':True})

def snapshot():
    result={'time':datetime.now().astimezone().isoformat(),'settings':read(ROOT/'SETTINGS.json')}
    result['daemon']=read(ROOT/'DAEMON.json') if (ROOT/'DAEMON.json').exists() else None
    result['daemon_alive']=bool(result['daemon'] and alive(result['daemon']['identity']))
    result['live']=read(ROOT/'LIVE.json') if (ROOT/'LIVE.json').exists() else {}
    result['phase']=read(ROOT/'PHASE.json') if (ROOT/'PHASE.json').exists() else {}
    result['teacher_completed']=len(list((ROOT/'teachers').glob('*/RESULT.json')))
    result['search_completed']=len(list((ROOT/'results').glob('*/RESULT.json')))
    result['failures']=[str(p) for name in ('results','teachers') for p in (ROOT/name).glob('*/FAILED.json')]
    result['report']=read(ROOT/'REPORT.json') if (ROOT/'REPORT.json').exists() else None
    print(__import__('json').dumps(result,ensure_ascii=False,indent=2))

def daemon():
    lock=ROOT/'DAEMON.lock';fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd)
    write(ROOT/'DAEMON.json',{'identity':identity(os.getpid()),'started':datetime.now().astimezone().isoformat()})
    try:
        session=read(ROOT/'SESSION.json')
        for n,h in session['sources'].items():
            if sha(ROOT/n)!=h or sha(ROOT/'snapshots/frozen'/n)!=h:raise ValueError('Session source changed')
        if not (ROOT/'TEACHERS_READY.json').exists():
            write(ROOT/'PHASE.json',{'phase':'lawful_teacher_size_and_context_fits','jobs':len(session['teacher_jobs'])})
            batch(session['teacher_jobs'])
            if any(not (Path(j['out'])/'RESULT.json').exists() for j in session['teacher_jobs']):raise RuntimeError('Teacher preparation incomplete')
            assemble(session)
        explore(read(ROOT/'TEACHERS_READY.json'))
        while not expired() and not (ROOT/'STOP').exists():
            # Event-driven coarse idling is local and costs no model/API tokens.
            # A supervised new version is a separate process, never a mutation
            # of workers currently running this frozen source.
            time.sleep(30)
        write(ROOT/'STOPPED_AT_DEADLINE.json',{'time':datetime.now().astimezone().isoformat(),'own_training_stopped':True})
    except Exception:
        write(ROOT/'DAEMON_EXIT.json',{'time':datetime.now().astimezone().isoformat(),'traceback':traceback.format_exc()})
        raise
    finally:lock.unlink(missing_ok=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','daemon','snapshot']);a=p.parse_args()
    {'prepare':prepare,'daemon':daemon,'snapshot':snapshot}[a.mode]()
