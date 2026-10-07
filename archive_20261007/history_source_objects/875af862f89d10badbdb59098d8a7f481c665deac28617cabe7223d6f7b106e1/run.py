"""Finite ROOT-gated dev0 graph adapter; inherited audited execution primitives.

No default run. Contract tests import definitions without numerical imports or
official IO. Two genuine states/arm, never synthetic terminal/epoch aliases.
"""
import ast,ctypes,hashlib,importlib.util,json,os,pathlib,subprocess,sys,time,traceback,zipfile
sys.dont_write_bytecode=True
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
H=pathlib.Path(__file__).resolve().parent
R=pathlib.Path(r'D:\AI+钢铁2\research\20261003_causal_reset')
SCI=H/'science.py'
BASE=R/'model_dream/after_parent_interval_feedback/runtime_v2'
ARMS=('onehop_raw_labels','screened_multihop_labels')
STATES=('selected','refit')
LOCAL_SOURCES=('run.py','science.py','contracts.py','CONTRACT_REPORT.json','PROTOCOL.md')
INPUTS=('worker_template.py','service_objective/teacher_adapter.py','data/dataset.npz','data/protocol.json',
        'data/parents_w07/dev0/predictions.npz','data/parents_w07/dev0/metadata.json',
        'reviews/LATENT_POOL_PARENT_ROOT_BOUNDARY_AUDIT.json')
PRIMITIVES=('resource_guard.py','reservations.py','cold_attempts.py','execution_mutex.py')

def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(pathlib.Path(p).read_text(encoding='utf-8-sig'))
def utc():
    from datetime import datetime,timezone
    return datetime.now(timezone.utc).isoformat()
def write(p,v):
    p=pathlib.Path(p).resolve()
    if not p.is_relative_to(H):raise ValueError('Own scientific outputs only')
    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.partial')
    tmp.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n',encoding='utf-8');os.replace(tmp,p)
def exclusive(p,v):
    p=pathlib.Path(p).resolve()
    if not p.is_relative_to(H):raise ValueError('Own exclusive receipt')
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8') as f:json.dump(v,f,indent=2,allow_nan=False)
def load(p,name):
    spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m);return m
def free():
    class S(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ('total','avail','page','availpage','virt','availvirt','extended')]
    s=S();s.length=ctypes.sizeof(s)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)):raise OSError('RAMquery')
    return s.avail/2**30
def identity():
    import psutil
    p=psutil.Process()
    return dict(pid=p.pid,create_time=p.create_time(),executable=p.exe(),cmdline=p.cmdline(),
                helper_sha256=sha(__file__),source_sha256=sha(SCI),time_utc=utc())
def lookup(pid):
    import psutil
    try:
        p=psutil.Process(pid)
        return dict(pid=p.pid,create_time=p.create_time(),executable=p.exe(),cmdline=p.cmdline(),rss_gib=p.memory_info().rss/2**30)
    except psutil.NoSuchProcess:return None
def primitives():return {name:load(BASE/name,'_graph_'+name[:-3]) for name in PRIMITIVES}
def new_guard(p):
    import psutil
    count=os.cpu_count() or 1
    return p['resource_guard.py'].PeriodicGuard(free,lambda:psutil.cpu_percent(interval=.15)*count/100,count,period=1.)
def native_check():
    from threadpoolctl import threadpool_info,threadpool_limits
    limits=threadpool_limits(limits=1);info=threadpool_info()
    if not info or any(v['num_threads']!=1 for v in info):raise RuntimeError('Measurednative1')
    return limits,info
def gate():
    g=read(H/'ROOT_GATE.json')
    if (g.get('status')!='ROOT_APPROVED_ONE_DEV0_GRAPH_PAIR' or g.get('fold')!='dev0'
            or g.get('fitcalls')!=4 or g.get('sparse_solves')!=2 or g.get('query_labels_in_graph') is not False
            or g.get('source_accepted') is not True or g.get('helper_sha256')!=sha(__file__)):
        raise ValueError('Explicit science and finiteROOT scope')
    if set(g.get('source_files',{}))!=set(LOCAL_SOURCES):raise ValueError('Complete localsourcegate')
    required=set(INPUTS)|{'model_dream/after_parent_interval_feedback/runtime_v2/'+n for n in PRIMITIVES}
    if set(g.get('input_bindings',{}))!=required:raise ValueError('Exact inheritedinputgate')
    for rel,digest in g['source_files'].items():
        if sha(H/rel)!=digest:raise ValueError('Localsource drift '+rel)
    for rel,digest in g['input_bindings'].items():
        if sha(R/rel)!=digest:raise ValueError('Inheritedsource/input drift '+rel)
    audit=read(R/'reviews/LATENT_POOL_PARENT_ROOT_BOUNDARY_AUDIT.json')
    if (audit.get('status')!='ROOT_METADATA_BOUNDARY_VERIFIED' or audit.get('failed')
            or audit['metadata_sha256']!=g['input_bindings']['data/parents_w07/dev0/metadata.json']
            or audit['parent_recipe_hash']!=g['parent_recipe_hash']
            or g.get('root_verified_query_parent_excluded') is not True):
        raise ValueError('Existing canonicaldev0 audit binding; no rerun')
    if (R/'STOP').exists() or (H/'STOP').exists():raise RuntimeError('OwnedSTOP')
    return g
def checked_partitions(np,indices,nrows,canonical=True):
    keys=('selection_train_idx','selection_valid_idx','train_idx','valid_idx')
    if set(indices)!=set(keys):raise ValueError('Exactpartitionkeys')
    for v in indices.values():
        if v.ndim!=1 or v.dtype.kind not in 'iu' or not len(v) or len(np.unique(v))!=len(v) or (v<0).any() or (v>=nrows).any():raise ValueError('Uniqueintegerrows')
    a,b,tr,va=[indices[k] for k in keys]
    if np.intersect1d(a,b).size or np.intersect1d(tr,va).size or not np.array_equal(np.sort(np.r_[a,b]),np.sort(tr)):
        raise ValueError('Overlappartition; neverfallback')
    if canonical and [len(v) for v in (a,b,tr,va)]!=[1100,276,1376,689]:raise ValueError('Canonicaldev0 sizes')
    return a,b,tr,va
def selective_decoder(np):
    # Exact AST-extracted inheritedfunction; no teacher module execution/Torch
    # import/builders. Rootbinds entire teacher_adapter source plus thiscaller.
    source=R/'service_objective/teacher_adapter.py';tree=ast.parse(source.read_text(encoding='utf-8-sig'))
    defs=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='selective_targets']
    if len(defs)!=1:raise ValueError('Unique auditedselective function')
    scope={'np':np,'zipfile':zipfile};exec(compile(ast.Module(body=defs,type_ignores=[]),str(source),'exec'),scope)
    return scope['selective_targets']

class GraphWrapper:
    def __init__(self,module,model):self.module=module;self.model=model
    def predict(self,x,parent,ids,*,self_eval=False):
        np=self.module.backend()[0];p=np.asarray(parent,float).copy()
        if p.shape!=(len(x),2) or not np.isfinite(p).all() or (p<=0).any():raise ValueError('MatchedpositiveIronparent')
        p[:,1]=self.model.predict(x,ids,allow_training_self_eval=self_eval)
        return p

def persist_stage(module,model,directory,stage,query_x,query_parent,query_ids,expected,curves,diagnostics,settings):
    np=module.backend()[0];label='selected' if stage=='selection' else 'refit'
    write(directory/(label+'_MODEL.json'),model.model.state())
    np.savez(directory/(label+'_INPUT.npz'),X=query_x,parent=query_parent,query_ids=query_ids)
    np.save(directory/(label+'_EXPECTED.npy'),expected)
    write(directory/(stage+'_CURVES.json'),curves);write(directory/(stage+'_DIAGNOSTICS.json'),diagnostics)
    write(directory/(stage+'_SETTINGS.json'),settings)
    files=[label+'_MODEL.json',label+'_INPUT.npz',label+'_EXPECTED.npy',stage+'_CURVES.json',stage+'_DIAGNOSTICS.json',stage+'_SETTINGS.json']
    write(directory/(stage+'_PERSISTED.json'),dict(status='FIXED_STAGE_MODEL_INPUT_PREDICTION_AND_CURVES_PERSISTED',stage=stage,time_utc=utc(),
         real_state=label,cold_attempted=False,file_sha256={name:sha(directory/name) for name in files}))
def verify_persisted(directory):
    for stage,label in (('selection','selected'),('refit','refit')):
        r=read(directory/(stage+'_PERSISTED.json'))
        required={label+'_MODEL.json',label+'_INPUT.npz',label+'_EXPECTED.npy',stage+'_CURVES.json',stage+'_DIAGNOSTICS.json',stage+'_SETTINGS.json'}
        if r.get('stage')!=stage or set(r.get('file_sha256',{}))!=required:raise ValueError('Exactpersisted state')
        for name,digest in r['file_sha256'].items():
            if sha(directory/name)!=digest:raise ValueError('Persistedhash drift')

class StageProxy:
    def __init__(self,module,directory,indices,arm,callback,state):
        self.module=module;self.directory=directory;self.indices=indices;self.arm=arm;self.callback=callback;self.state=state
    def fit_predict(self,config,x,y,parent,query_x,query_parent,names,seed,selection_y=None,selected_settings=None,callback=None):
        np=self.module.backend()[0]
        if (selection_y is None)==(selected_settings is None):raise ValueError('ExactstageXOR')
        if config!={'arm':self.arm}:raise ValueError('Fixedarm')
        stage='selection' if selection_y is not None else 'refit'
        fitkey,qkey=('selection_train_idx','selection_valid_idx') if stage=='selection' else ('train_idx','valid_idx')
        fitids=self.indices[fitkey].tolist();queryids=self.indices[qkey].tolist()
        if set(fitids)&set(queryids) or len(x)!=len(fitids) or len(query_x)!=len(queryids):raise ValueError('Exactlabelsupport excludesallqueries')
        settings={**self.module.FIXED,'arm':self.arm,'fixed_stage':1,'checkpoint_search':False}
        if selected_settings is not None and selected_settings!=settings:raise ValueError('Fixedownrefitsettings')
        self.callback();self.state['phase']=stage+'_fit'
        # Sole scientificfit invocation. No queryX/y, parent or seed delivered.
        raw=self.module.fit(fit_x=x,fit_time=y[:,1],names=names,fit_ids=fitids,arm=self.arm)
        model=GraphWrapper(self.module,raw);self.state.setdefault('returned',[]).append(stage);self.callback()
        prediction=model.predict(query_x,query_parent,queryids)
        train=model.predict(x,parent,fitids,self_eval=True)
        if not np.array_equal(prediction[:,0],query_parent[:,0]):raise ValueError('Ironunchanged')
        row=dict(stage=1,fit_time_mae_min=float(abs(train[:,1]-y[:,1]).mean()),fit_self_eval_honest_LOO=False,
                 fitcalls=1,sparse_solves=raw.certificate['solve_calls'],optimizer_updates=0,epochs=0,checkpoint_selected=False)
        if selection_y is not None:
            sy=np.asarray(selection_y,float)
            if sy.shape!=query_parent.shape or not np.isfinite(sy).all() or (sy<=0).any():raise ValueError('Metriconlyinnerlabels')
            row.update(selection_time_mae_min=float(abs(prediction[:,1]-sy[:,1]).mean()),parent_inner_mae_min=float(abs(query_parent[:,1]-sy[:,1]).mean()))
        diag={**raw.certificate,'query_ids_exclude_all_fit_labels':True,'seed_received_but_not_used':seed,'fitlabels_noqueryparams':True}
        self.state['phase']=stage+'_persist';persist_stage(self.module,model,self.directory,stage,query_x,query_parent,self.indices[qkey],prediction,[row],diag,settings)
        self.state.setdefault('persisted',[]).append(stage);self.state['phase']=stage+'_complete'
        return dict(model=model,prediction=prediction,train_prediction=train,curves=[row],diagnostics=diag,selected_settings=settings)

def verify_reservation(p):
    me=identity();deadline=time.monotonic()+5
    while True:
        ledger=R/'OWNED_START_RESERVATIONS/LEDGER.json'
        if ledger.exists():
            found=[e for e in read(ledger)['entries'] if e.get('state')=='LAUNCHED' and e.get('identity',{}).get('pid')==me['pid']]
            if found:
                e=found[0]
                if len(found)!=1 or e['token']!=sys.argv[-1] or not p['reservations.py'].same(e['identity'],me) or e['budget_gib']!=1.4 or e['helper_sha256']!=sha(__file__) or e['source_sha256']!=sha(SCI):raise ValueError('Exactownedreservation')
                return
        if time.monotonic()>=deadline:raise ValueError('No ownedreservation; nofit')
        time.sleep(.05)
def fit_arm(arm):
    g=gate();p=primitives();verify_reservation(p);guard=new_guard(p);guard.admission();d=H/'PRIVATE'/arm
    if (d/'START.json').exists():raise RuntimeError('Armstart exists; nofitretry')
    exclusive(d/'START.json',identity());state={'phase':'admitted','persisted':[]};tick=time.monotonic()
    try:
        module=load(SCI,'_graphscience');np=module.backend()[0];limits,native=native_check();worker=load(R/'worker_template.py','_graph_originalworker')
        def check():
            guard.check()
            if (R/'STOP').exists() or (H/'STOP').exists():raise RuntimeError('OwnedSTOP')
        check()
        with np.load(R/'data/dataset.npz',allow_pickle=False) as z:x=z['X'].astype(float);names=z['names'].tolist()
        with np.load(R/'data/parents_w07/dev0/predictions.npz',allow_pickle=False) as z:
            indices={k:z[k].copy() for k in ('selection_train_idx','selection_valid_idx','train_idx','valid_idx')}
            parents={k:z[k].copy() for k in ('selection_train_oof','selection_valid_pred','train_oof','valid_pred')}
        a,b,tr,va=checked_partitions(np,indices,len(x));check()
        meta=read(R/'data/parents_w07/dev0/metadata.json')
        if meta.get('full_training_weights_used') is not False or meta['parent_recipe_hash']!=g['parent_recipe_hash']:raise ValueError('Exactlocalparent')
        del meta
        decoder=selective_decoder(np);y=decoder(R/'data/dataset.npz',len(x),tr.tolist());check()
        if not np.isnan(y[va]).all() or not np.isfinite(y[tr]).all() or (y[tr]<=0).any():raise ValueError('Outerlabels remainNaN')
        write(d/'DECODE_RECEIPT.json',dict(decoded_rows=len(tr),outer_decoded_rows=0,outer_target_rows_remain_NaN=len(va),
              method='Exact ASTextracted inheritedselective_targets; no teacherinitialization',teacher_adapter_sha256=sha(R/'service_objective/teacher_adapter.py')))
        proxy=StageProxy(module,d,indices,arm,check,state)
        selected,final=worker.learning_calls(proxy,{'arm':arm},x,y,parents,names,indices,20261004,callback=check)
        verify_persisted(d)
        solves=selected['diagnostics']['solve_calls']+final['diagnostics']['solve_calls']
        if solves!=(2 if arm=='screened_multihop_labels' else 0):raise ValueError('Exactarm sparsebudget')
        write(d/'CURVES.json',dict(selection=selected['curves'],refit=final['curves']))
        write(d/'FIT_COMPLETE.json',dict(status='TWO_REAL_STATES_PERSISTED_COLD_PENDING',actual_fitcalls=2,sparse_solves=solves,
              epochs=0,optimizer_updates=0,training_VJP_calls=0,state_count=2,arm=arm,parent_inner_mae_min=selected['curves'][0]['parent_inner_mae_min'],
              inner_time_mae_min=selected['curves'][0]['selection_time_mae_min'],outer_scored=False,official_gain=False,checkpoint_search=False))
        check();gate();write(d/'FIT_ONLY_REPORT.json',dict(status='FIT_RETURN_COMPLETE_NO_COLD_YET',identity=identity(),seconds=time.monotonic()-tick,
              resources=guard.report(),native=native,actual_fitcalls=2,sparse_solves=solves,automatic_fit_retry=False))
    except BaseException as error:
        write(d/('FAILURE_'+str(time.time_ns())+'.json'),dict(error=repr(error),traceback=traceback.format_exc(),state=state,resources=guard.report(),automatic_fit_retry=False))
        raise

def cold_child(arm,label,attempt_name):
    gate();p=primitives();guard=new_guard(p);d=H/'PRIVATE'/arm;verify_persisted(d)
    attempt=(d/(label+'_COLD_ATTEMPTS')/attempt_name).resolve()
    if not attempt.is_relative_to(d.resolve()) or not attempt.name.startswith('attempt_') or not (attempt/'INTENT.json').exists():raise ValueError('Uniquecoldscope')
    exclusive(attempt/'START.json',identity())
    held=None
    try:
        held=p['execution_mutex.py'].acquire(R);guard.admission();module=load(SCI,'_coldgraph');np=module.backend()[0];limits,native=native_check();guard.check()
        with np.load(d/(label+'_INPUT.npz'),allow_pickle=False) as z:
            if set(z.files)!={'X','parent','query_ids'}:raise ValueError('Coldtarget-freeinput')
            x,parent,ids=z['X'],z['parent'],z['query_ids']
        model=GraphWrapper(module,module.Model.restore(read(d/(label+'_MODEL.json'))))
        prediction=model.predict(x,parent,ids.tolist());order=np.arange(len(x))[::-1]
        reorder=model.predict(x[order],parent[order],ids[order].tolist())
        batched=np.vstack([model.predict(x[s:s+73],parent[s:s+73],ids[s:s+73].tolist()) for s in range(0,len(x),73)])
        if not np.array_equal(reorder,prediction[order]) or not np.array_equal(batched,prediction):raise ValueError('Exactcoldorder/batchcontract')
        np.save(attempt/'FRESH.npy',prediction);guard.check();gate()
        write(attempt/'RECEIPT.json',dict(status='FRESH_TARGETFREE_STATE_RESTORED_AND_PREDICTED',identity=identity(),resources=guard.report(),native=native,
             source_sha256=sha(SCI),model_sha256=sha(d/(label+'_MODEL.json')),input_sha256=sha(d/(label+'_INPUT.npz')),output_sha256=sha(attempt/'FRESH.npy'),
             actual_fitcalls=0,model_restores=1,query_labels_decoded=0,row_order_exact=True,batch_exact=True))
    except BaseException as error:
        write(attempt/('FAILURE_'+str(time.time_ns())+'.json'),dict(error=repr(error),resources=guard.report(),actual_fitcalls=0));raise
    finally:
        if held is not None:held.close()
def cold_arm(arm):
    gate();p=primitives();guard=new_guard(p);guard.admission();d=H/'PRIVATE'/arm;verify_persisted(d)
    if not p['cold_attempts.py'].inspect_identity(read(d/'START.json'),lookup)['exited']:raise RuntimeError('Fitchildstilllive')
    token=p['cold_attempts.py'].acquire_lock(d,identity(),lookup)
    try:
        module=load(SCI,'_samegraph');np=module.backend()[0];limits,native=native_check();out={}
        for label in STATES:
            guard.check()
            with np.load(d/(label+'_INPUT.npz'),allow_pickle=False) as z:x,parent,ids=z['X'],z['parent'],z['query_ids']
            model=GraphWrapper(module,module.Model.restore(read(d/(label+'_MODEL.json'))));same=model.predict(x,parent,ids.tolist())
            expected=np.load(d/(label+'_EXPECTED.npy'),allow_pickle=False)
            if not np.array_equal(same,expected):raise ValueError('Samestateexact')
            np.save(d/(label+'_SAME.npy'),same);guard.admission()
            globaltoken=p['cold_attempts.py'].acquire_lock(H,identity(),lookup)
            try:
                attempt=p['cold_attempts.py'].new_attempt(d,label,lookup,identity())
                cmd=[sys.executable,'-X','utf8','-B',str(H/'run.py'),'--cold',arm,label,attempt.name]
                child=subprocess.Popen(cmd,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0));write(attempt/'LAUNCH.json',lookup(child.pid));code=child.wait()
            finally:p['cold_attempts.py'].release_lock(H,globaltoken)
            if code!=0 or not (attempt/'RECEIPT.json').exists():raise RuntimeError('Freshcoldfailed; neverfallback')
            fresh=np.load(attempt/'FRESH.npy',allow_pickle=False);receipt=read(attempt/'RECEIPT.json')
            if (not p['reservations.py'].same(receipt['identity'],read(attempt/'LAUNCH.json'))
                    or not np.array_equal(fresh,expected) or receipt['output_sha256']!=sha(attempt/'FRESH.npy')
                    or receipt['model_sha256']!=sha(d/(label+'_MODEL.json'))
                    or receipt['input_sha256']!=sha(d/(label+'_INPUT.npz')) or receipt['source_sha256']!=sha(SCI)):
                raise ValueError('Freshidentity/hash/output')
            out[label]=dict(same_exact=True,fresh_exact=True,attempt=attempt.name,receipt_sha256=sha(attempt/'RECEIPT.json'),fresh_model_restores=1)
        write(d/'COLD_COMPLETE.json',dict(status='TWO_REAL_STATES_SAME_FRESH_EXACT',states=out,fresh_state_count=2,same_state_count=2,actual_new_fitcalls=0))
    finally:p['cold_attempts.py'].release_lock(d,token)
def pair():
    gate();p=primitives();guard=new_guard(p);guard.admission();exclusive(H/'PAIR_START.json',identity());pending=list(ARMS);running={};results={}
    while pending or running:
        if pending:
            arm=pending[0];cmd=[sys.executable,'-X','utf8','-B',str(H/'run.py'),'--fit-arm',arm,'--reservation-token','{reservation_token}']
            import psutil
            scheduler=p['reservations.py'].Launcher(R/'OWNED_START_RESERVATIONS',lookup,lambda:(free(),psutil.cpu_percent(interval=.15)*(os.cpu_count() or 1)/100),identity())
            logs=[]
            def start(command):
                log=(H/(arm+'.log')).open('x',encoding='utf-8');logs.append(log)
                return subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            try:
                child,reservation=scheduler.launch(cmd,H/'PRIVATE'/arm/'START.json',sha(__file__),sha(SCI),start,budget=1.4)
                write(H/(arm+'_RESERVATION.json'),reservation);running[arm]=(child,logs[0]);pending.pop(0)
            except p['reservations.py'].Deferred:
                for log in logs:log.close()
                if not running:break
        for arm,(child,log) in list(running.items()):
            if child.poll() is not None:results[arm]={'fit_exit':child.returncode};log.close();del running[arm]
        if running:time.sleep(.5)
    # Both fits exit first; cold is finite FIFO and never repeats fits.
    if not pending and len(results)==2 and all(r['fit_exit']==0 for r in results.values()):
        for arm in ARMS:
            try:
                guard.admission();cmd=[sys.executable,'-X','utf8','-B',str(H/'run.py'),'--resume-cold',arm]
                child=subprocess.Popen(cmd,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0));write(H/(arm+'_COLD_LAUNCH.json'),lookup(child.pid));results[arm]['cold_exit']=child.wait()
                if child.returncode:break
            except p['resource_guard.py'].ResourceDeferred:results[arm]['cold_deferred_before_launch']=True;break
    fitreports={arm:read(H/'PRIVATE'/arm/'FIT_COMPLETE.json') for arm in ARMS if (H/'PRIVATE'/arm/'FIT_COMPLETE.json').exists()}
    complete=not pending and len(results)==2 and all(r['fit_exit']==0 and r.get('cold_exit')==0 for r in results.values())
    if complete and (sum(r['actual_fitcalls'] for r in fitreports.values())!=4 or sum(r['sparse_solves'] for r in fitreports.values())!=2):raise ValueError('Exactpairbudget')
    report=dict(status='COMPLETE_FIXED_DEV0_PAIR' if complete else 'INCOMPLETE_OR_DEFERRED_NO_FIT_RETRY',results=results,pending=pending,fit_reports=fitreports,
                actual_fitcalls=sum(r['actual_fitcalls'] for r in fitreports.values()),sparse_solves=sum(r['sparse_solves'] for r in fitreports.values()),
                fresh_state_count=4 if complete else None,outer_scored=False,official_gain=False,automatic_dev1_or_fullfit=False,resources=guard.report())
    if complete:
        c,t=[fitreports[a] for a in ARMS]
        if c['parent_inner_mae_min']!=t['parent_inner_mae_min']:raise ValueError('Exactsameparentmetric')
        report.update(treatment_minus_control_inner_min=t['inner_time_mae_min']-c['inner_time_mae_min'],
            treatment_minus_parent_inner_min=t['inner_time_mae_min']-t['parent_inner_mae_min'],
            proposed_dev1_eligible=t['inner_time_mae_min']<min(c['inner_time_mae_min'],t['parent_inner_mae_min']),requires_root_result_review_before_dev1=True)
    write(H/'PAIR_REPORT.json',report)
def main():
    args=sys.argv[1:]
    if args==['--preflight']:
        gate();print(json.dumps(dict(status='STDLIB_SOURCE_GATE_ONLY',numeric_imports=0,actual_fitcalls=0)));return
    if args==['--pair']:pair();return
    if len(args)==4 and args[0]=='--fit-arm' and args[1] in ARMS and args[2]=='--reservation-token':fit_arm(args[1]);return
    if len(args)==2 and args[0]=='--resume-cold' and args[1] in ARMS:cold_arm(args[1]);return
    if len(args)==4 and args[0]=='--cold' and args[1] in ARMS and args[2] in STATES:cold_child(*args[1:]);return
    raise ValueError('Explicitroot-gated modeonly')
if __name__=='__main__':main()
