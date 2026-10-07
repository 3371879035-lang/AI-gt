"""Root-gated fit-X decorrelation caller; unchanged finite worker/cold shell ancestry retained."""
import uuid,os,sys,ctypes,pathlib,hashlib,json,importlib.util,subprocess,time,traceback
sys.dont_write_bytecode=True
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
H=pathlib.Path(__file__).resolve().parent;P=H.parent;R=P.parents[1];SCI=P/'main.py';BASE_RUNTIME=R/'model_dream/after_parent_interval_feedback/runtime_v2'
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def free():
    class S(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ('total','avail','page','availpage','virt','availvirt','extended')]
    s=S();s.length=ctypes.sizeof(s)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)):raise OSError('RAM query')
    return s.avail/2**30
def json_scalar(v):
    if type(v).__module__.startswith('numpy') and hasattr(v,'item') and getattr(v,'ndim',None)==0:return v.item()
    raise TypeError('Unsupported JSON object '+str(type(v)))
def write(p,v):
    p=pathlib.Path(p);tmp=p.with_suffix(p.suffix+'.partial');tmp.write_text(json.dumps(v,indent=2,allow_nan=False,default=json_scalar)+'\n',encoding='utf-8');os.replace(tmp,p)
def load(p,name):
    spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
resources=load(BASE_RUNTIME/'resource_guard.py','_resources')
attempts=load(BASE_RUNTIME/'cold_attempts.py','_cold_attempt_identities')
execution=load(BASE_RUNTIME/'execution_mutex.py','_child_execution_mutex')
reservations=load(BASE_RUNTIME/'reservations.py','_owned_profile_reservations')
qualification=load(P/'runtime_contract.py','_stablex_counters')
def process_lookup(pid):
    import psutil
    try:
        p=psutil.Process(pid);return dict(pid=p.pid,create_time=p.create_time(),executable=p.exe(),cmdline=p.cmdline(),rss_gib=p.memory_info().rss/2**30)
    except psutil.NoSuchProcess:return None
    # AccessDenied/other unavailable identities deliberately propagate.
def verify_persisted(directory):
    for stage in ('selection','refit'):
        path=directory/(stage+'_PERSISTED.json')
        if not path.exists():raise ValueError('Missing persisted stage receipt '+stage)
        receipt=json.loads(path.read_text(encoding='utf-8'))
        names=('selected','selection_terminal') if stage=='selection' else ('refit','refit_terminal')
        required={stage+'_CURVES.json',stage+'_DIAGNOSTICS.json',stage+'_SETTINGS.json'}|{n+s for n in names for s in ('.pt','_INPUT.npz','_EXPECTED.npy')}
        if receipt.get('status')!='SUCCESSFUL_STAGE_PERSISTED' or receipt.get('stage')!=stage or not required.issubset(receipt.get('file_sha256',{})):raise ValueError('Incomplete persisted receipt '+stage)
        for name,digest in receipt['file_sha256'].items():
            path=(directory/name).resolve()
            if not path.is_relative_to(directory.resolve()) or not path.exists() or sha(path)!=digest:raise ValueError('Persisted state hash mismatch '+name)
    return True
def identity():
    import psutil
    p=psutil.Process()
    return dict(pid=p.pid,create_time=p.create_time(),executable=p.exe(),cmdline=p.cmdline(),argv=list(sys.argv),source_sha256=sha(SCI),main_sha256=sha(SCI),numeric_source_sha256=sha(P/'source.py'),helper_sha256=sha(__file__),resource_sha256=sha(BASE_RUNTIME/'resource_guard.py'))
def exclusive_start(path,receipt):
    with pathlib.Path(path).open('x',encoding='utf-8') as f:json.dump(receipt,f,indent=2)
def new_guard():
    import psutil
    count=os.cpu_count() or 1
    return resources.PeriodicGuard(free,lambda:psutil.cpu_percent(interval=.15)/100*count,count,period=1.)
def gate():
    if sha(SCI)!='d6fc98935ceaf8926310eb5f253ba0f451c18e2e7db4a33026391e6c1729b18a' or sha(P/'source.py')!='0422a20bf38d334b5579e9604feef3baab15f9a7b470c9b3d1f806991539b047':raise ValueError('Frozen wrapper/core drift')
    if (R/'STOP').exists() or (H/'STOP').exists():raise RuntimeError('Owned STOP before admission')
    p=H/'ROOT_GATE.json'
    if not p.exists():raise ValueError('No root gate; official execution prohibited')
    g=json.loads(p.read_text(encoding='utf-8-sig'))
    if g['status']!='ROOT_APPROVED_ONE_PAIRED_INTERNAL_ENGINEERING' or g['helper_sha256']!=sha(__file__):raise ValueError('Root gate identity')
    for rel,digest in g['source_files'].items():
        target=(P/rel).resolve()
        if not target.is_relative_to(P.resolve()) or sha(target)!=digest:raise ValueError('Source drift '+rel)
    for rel,digest in g['input_bindings'].items():
        target=(R/rel).resolve()
        if not target.is_relative_to(R.resolve()) or sha(target)!=digest:raise ValueError('Input drift '+rel)
    required={'main.py','source.py','PROTOCOL.json','MANIFEST.json','ROOT_GATE.json','HISTORY_BINDINGS.json','GENERATED_REPORT.json','runtime_contract.py','actual_engineering/run.py','actual_engineering/ANCESTRY_BINDINGS.json','actual_engineering/GENERATED_CALLER_REPORT.json'}
    needed={'data/dataset.npz','data/protocol.json','data/parents_w07/dev0/predictions.npz','data/parents_w07/dev0/metadata.json','worker_template.py','service_objective/teacher_adapter.py'}
    needed|={'model_dream/after_parent_interval_feedback/runtime_v2/'+name for name in ('resource_guard.py','cold_attempts.py','execution_mutex.py','reservations.py')}
    if not required.issubset(g['source_files']) or not needed.issubset(g['input_bindings']):raise ValueError('Incomplete frozen source/input/primitive gate')
    for rel,expected in g.get('audit_bindings',{}).items():
        target=(R/rel).resolve()
        if not target.is_relative_to(R.resolve()) or sha(target)!=expected:raise ValueError('Audit binding drift '+rel)
    required_audits={'reviews/LATENT_POOL_PARENT_ROOT_BOUNDARY_AUDIT.json','reviews/LATENT_POOL_PARENT_ROOT_BOUNDARY_COMPACT.json','reviews/LATENT_POOL_RUNTIME_V3_INDEPENDENT_REVIEW.json','reviews/PARENT_WORLD_DIAGNOSTIC_ROOT_RESULT_REVIEW.json','reviews/PARENT_INTERVAL_ROOT_ENGINEERING_RESULT_REVIEW.json'}
    if not required_audits.issubset(g.get('audit_bindings',{})):raise ValueError('Missing parent/v3/diagnostic audit chain')
    compact=json.loads((R/'reviews/LATENT_POOL_PARENT_ROOT_BOUNDARY_COMPACT.json').read_text(encoding='utf-8-sig'))
    if compact.get('status')!='ROOT_METADATA_BOUNDARY_VERIFIED' or compact.get('check_count')!=4678 or compact.get('failed')!=[]:raise ValueError('Parent4678 boundary audit incomplete')
    if compact.get('metadata_sha256')!=g['input_bindings']['data/parents_w07/dev0/metadata.json'] or compact.get('parent_recipe_hash')!=g['parent_recipe_hash'] or compact.get('complete_local_evidence_sha256')!=g['audit_bindings']['reviews/LATENT_POOL_PARENT_ROOT_BOUNDARY_AUDIT.json']:raise ValueError('Parent4678 audit ancestry identity')
    if not g.get('source_peer_review') or not g.get('runtime_peer_review') or any(rel not in g.get('audit_bindings',{}) for rel in (g['source_peer_review'],g['runtime_peer_review'])):raise ValueError('Fresh source/runtime peer hashes required')
    manifest=json.loads((P/'MANIFEST.json').read_text(encoding='utf-8-sig'))
    for rel,meta in manifest['files'].items():
        target=(P/rel).resolve()
        if not target.is_relative_to(P.resolve()) or sha(target)!=meta['sha256']:raise ValueError('Frozen manifest drift '+rel)
    scientific=json.loads((P/'ROOT_GATE.json').read_text(encoding='utf-8-sig'))
    if scientific.get('status')!='ROOT_APPROVED_ONE_BOUNDED_INTERNAL_PAIR' or scientific.get('source_peer_approved') is not True or scientific.get('outer_labels_authorized') is not False or scientific.get('automatic_fit_retry') is not False:raise ValueError('Scientific root-only gate boundary')
    if scientific.get('resource_contract')!=dict(native_threads=1,interop_threads=1,preimport_gib=5.9,runtime_reserve_gib=5.,total_core_cap=20,unknown_worker_gib=1.4) or scientific.get('manifest_sha256')!=sha(P/'MANIFEST.json'):raise ValueError('Scientific resource/manifest gate')
    for rel in ('source.py','main.py','PROTOCOL.json','GENERATED_REPORT.json'):
        if scientific.get('source_bindings',{}).get(rel)!=sha(P/rel):raise ValueError('Scientific source gate '+rel)
    return g
def fixed_probe_diagnostics(module,model,fit_x,fit_parent):
    np=module.np
    if model.net is None:raw=fit_parent[:,1];slope=np.ones(len(fit_x))
    else:
        with module.torch.no_grad():value=model.net(module.torch.from_numpy(model.prep.transform(fit_x))).numpy()
        slope=1.+value[:,0];raw=fit_parent[:,1]+value[:,0]*(fit_parent[:,1]-model.center)+model.scale*value[:,1]
    return dict(fit_probe_rows=len(fit_x),parent_slope_abs_mean=float(np.abs(slope).mean()),nominal_floor_count=int((raw<1e-6).sum()),no_additional_fit=True,no_extra_VJPs=True,no_query_labels=True,scope='Ownfit fixedparameter slope/floor only; no oldvariance statistics or benefit proof')

def persist_stage(module,result,directory,stage,query_x,query_parent,fit_x=None):
    np=module.np
    write(directory/(stage+'_CURVES.json'),result['curves']);write(directory/(stage+'_DIAGNOSTICS.json'),result['diagnostics']);write(directory/(stage+'_SETTINGS.json'),result['selected_settings'])
    names=('selected','selection_terminal') if stage=='selection' else ('refit','refit_terminal')
    for name,model in zip(names,(result['model'],result['terminal_model'])):
        model.save(directory/(name+'.pt'));np.savez(directory/(name+'_INPUT.npz'),X=query_x,parent=query_parent);np.save(directory/(name+'_EXPECTED.npy'),model.predict(query_x,query_parent))
    files=[stage+'_CURVES.json',stage+'_DIAGNOSTICS.json',stage+'_SETTINGS.json']+[name+suffix for name in names for suffix in ('.pt','_INPUT.npz','_EXPECTED.npy')]
    write(directory/(stage+'_PERSISTED.json'),dict(status='SUCCESSFUL_STAGE_PERSISTED',stage=stage,models=list(names),cold_attempted=False,file_sha256={name:sha(directory/name) for name in files}))
class StagePersistProxy:
    def __init__(self,module,directory,state):self.module=module;self.directory=directory;self.state=state
    def fit_predict(self,*args,**kwargs):
        stage='selection' if kwargs.get('selection_y') is not None else 'refit';self.state['phase']=stage
        result=self.module.fit_predict(*args,**kwargs);self.state.setdefault('learner_returned_stages',[]).append(stage);self.state['phase']=stage+'_persist'
        # Count stage as persisted before optional no-fit diagnostics, so an
        # auxiliary diagnostic failure cannot erase successful learner evidence.
        persist_stage(self.module,result,self.directory,stage,args[4],args[5]);self.state['completed_stages'].append(stage)
        qualified=qualification.qualify_returned_stage(result,stage,True,self.state.get('selection_settings'));write(self.directory/(stage+'_QUALIFIED_DIAGNOSTICS.json'),qualified)
        if stage=='selection':self.state['selection_settings']=dict(result['selected_settings'])
        self.state.setdefault('qualified_stages',[]).append(stage)
        self.state['phase']=stage+'_fixed_probe';write(self.directory/(stage+'_FIXED_PROBE.json'),{name:fixed_probe_diagnostics(self.module,model,args[1],args[3]) for name,model in zip(('selected','selection_terminal') if stage=='selection' else ('refit','refit_terminal'),(result['model'],result['terminal_model']))});self.state['phase']=stage+'_complete'
        return result
def launch_receipt(child,cmd,destination):
    import psutil
    p=psutil.Process(child.pid)
    write(destination,dict(pid=p.pid,create_time=p.create_time(),executable=p.exe(),cmdline=p.cmdline(),argv=cmd,source_sha256=sha(SCI),helper_sha256=sha(__file__)))
def cold_checks(module,directory,label,guard):
    verify_persisted(directory);np=module.np;guard.check()
    with np.load(directory/(label+'_INPUT.npz'),allow_pickle=False) as z:
        if set(z.files)!={'X','parent'}:raise ValueError('Cold target-free')
        x=z['X'];parent=z['parent']
    expected=np.load(directory/(label+'_EXPECTED.npy'),allow_pickle=False)
    guard.check();model=module.Model.load(directory/(label+'.pt'));same=model.predict(x,parent);np.save(directory/(label+'_SAME.npy'),same);guard.check()
    guard.admission(additional=1,minimum_gib=5.9)
    try:token=attempts.acquire_lock(H,identity(),process_lookup)
    except RuntimeError as e:raise resources.ResourceDeferred(str(e))
    try:
        attempt=attempts.new_attempt(directory,label,process_lookup,identity())
        # Every attempt independently reloads the model. Legacy FRESH/START/
        # failures stay unchanged; an existing output is never a success cache.
        cmd=[sys.executable,'-X','utf8','-B',str(H/'run.py'),'--cold',str(directory),label,attempt.name];child=subprocess.Popen(cmd,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0));launch_receipt(child,cmd,attempt/'LAUNCH.json');code=child.wait()
        if code==75:raise resources.ResourceDeferred('Fresh cold deferred; unique attempt retained')
        if code!=0:raise RuntimeError('Fresh cold exit='+str(code))
    finally:attempts.release_lock(H,token)
    fresh_path=attempt/'FRESH.npy';receipt_path=attempt/'RECEIPT.json'
    if not receipt_path.exists():raise RuntimeError('Fresh output lacks completed identity/resource receipt; do not fabricate cold success')
    receipt=json.loads(receipt_path.read_text(encoding='utf-8'))
    if receipt['identity']['helper_sha256']!=sha(__file__) or receipt['identity']['source_sha256']!=sha(SCI) or receipt['identity']['main_sha256']!=sha(SCI):raise ValueError('Cold identity/source drift')
    if receipt.get('attempt_id')!=attempt.name or receipt.get('output_sha256')!=sha(fresh_path) or receipt.get('input_sha256')!=sha(directory/(label+'_INPUT.npz')) or receipt.get('model_sha256')!=sha(directory/(label+'.pt')):raise ValueError('Fresh attempt input/model/output receipt mismatch')
    fresh=np.load(fresh_path,allow_pickle=False)
    if not np.array_equal(same,expected) or not np.array_equal(fresh,expected):raise ValueError(label+' same-order cold mismatch')
    perm=np.arange(len(x))[::-1];reorder=model.predict(x[perm],parent[perm])[np.argsort(perm)];np.save(directory/(label+'_REORDERED.npy'),reorder);guard.check()
    scale=max(1.,model.scale,float(np.abs(expected).max(initial=0)),float(np.abs(parent).max(initial=0)));tolerance=float(32*np.finfo(np.float64).eps*scale);error=float(np.abs(reorder-expected).max(initial=0))
    if error>tolerance:raise ValueError(label+' roworder compatibility failed')
    return dict(same_order_same_cold_exact=True,same_order_fresh_cold_exact=True,row_reorder_maxabs=error,row_reorder_atol=tolerance,row_reorder_criterion='Declared32float64eps physical-scale compatibility; not roworder bitwise')
def finish_cold(module,directory,guard):
    evidence={}
    for label in ('selected','selection_terminal','refit','refit_terminal'):
        evidence[label]=cold_checks(module,directory,label,guard);write(directory/'COLD_PROGRESS.json',evidence)
    write(directory/'COLD_COMPLETE.json',dict(status='PERSISTED_MODELS_COLD_VERIFIED',evidence=evidence,resources=guard.report(),identity=identity(),new_fit_calls=0))
    return evidence
def write_failure_preserved(directory,payload):
    first=directory/'FAILURE.json'
    try:
        with first.open('x',encoding='utf-8') as f:json.dump(payload,f,indent=2,allow_nan=False,default=json_scalar)
        return first
    except FileExistsError:
        unique=directory/('FAILURE_attempt_'+str(time.time_ns())+'_'+uuid.uuid4().hex+'.json')
        with unique.open('x',encoding='utf-8') as f:json.dump(payload,f,indent=2,allow_nan=False,default=json_scalar)
        return unique

def record_failure(directory,state,guard,error):
    status='DEFERRED_COLD_NO_RETRAIN' if isinstance(error,resources.ResourceDeferred) and state['phase']=='cold' else 'FAILED_PRESERVED_COMPLETED_STAGES'
    write_failure_preserved(directory,dict(status=status,error=repr(error),traceback=traceback.format_exc(),phase=state['phase'],completed_stages=state['completed_stages'],learner_returned_stages=state.get('learner_returned_stages',[]),resources=guard.report(),identity=identity(),missing_states_not_invented=True,automatic_fit_retry=False))
def verify_launch_reservation():
    # Parent may still be finishing its atomic receipt after Popen; bounded
    # stdlib-only wait, never a fit retry. Unknown/mismatched identity fails.
    me=identity();deadline=time.monotonic()+5
    while True:
        ledger=R/'OWNED_START_RESERVATIONS/LEDGER.json'
        if ledger.exists():
            entries=json.loads(ledger.read_text('utf-8')).get('entries',[])
            found=[e for e in entries if e.get('state')=='LAUNCHED' and e.get('identity',{}).get('pid')==me['pid']]
            if found:
                if len(found)!=1 or found[0]['token']!=sys.argv[-1] or not reservations.same(found[0]['identity'],me) or found[0].get('budget_gib')!=1.4 or found[0]['helper_sha256']!=sha(__file__) or found[0]['source_sha256']!=sha(SCI):raise ValueError('Worker launch reservation drift')
                return
        if time.monotonic()>=deadline:raise ValueError('No exact root-owned launch reservation; no fit')
        time.sleep(.05)

def actual_arm(arm):
    g=gate();verify_launch_reservation();guard=new_guard();guard.admission()
    directory=H/'PRIVATE'/arm
    if (directory/'START.json').exists() or (directory/'FIT_COMPLETE.json').exists():raise RuntimeError('Existing arm record; automatic fit retry prohibited')
    # Original main pre-numeric5.9GiB guard executes before numerical imports.
    wrapper=load(SCI,'_original_adapter');module=wrapper._backend();np=module.np
    worker=load(R/'worker_template.py','_original_worker');directory=H/'PRIVATE'/arm;directory.mkdir(parents=True,exist_ok=True);exclusive_start(directory/'START.json',identity());start=time.monotonic();state=dict(phase='input',completed_stages=[])
    try:
        def callback():
            guard.check()
            if (R/'STOP').exists() or (H/'STOP').exists():raise RuntimeError('Owned STOP')
        with np.load(R/'data/dataset.npz',allow_pickle=False) as z:x=z['X'].astype(float);names=z['names'].tolist()
        with np.load(R/'data/parents_w07/dev0/predictions.npz',allow_pickle=False) as z:
            indices={k:z[k].astype(int) for k in ('selection_train_idx','selection_valid_idx','train_idx','valid_idx')};parents={k:z[k].copy() for k in ('selection_train_oof','selection_valid_pred','train_oof','valid_pred')}
        a,b,tr,va=[indices[k] for k in ('selection_train_idx','selection_valid_idx','train_idx','valid_idx')]
        if any(len(np.unique(v))!=len(v) or (v<0).any() or (v>=len(x)).any() for v in indices.values()) or np.intersect1d(a,b).size or np.intersect1d(tr,va).size or not np.array_equal(np.sort(np.r_[a,b]),np.sort(tr)):raise ValueError('Partition')
        meta=json.loads((R/'data/parents_w07/dev0/metadata.json').read_text(encoding='utf-8-sig'))
        if meta.get('full_training_weights_used') is not False or meta['parent_recipe_hash']!=g['parent_recipe_hash']:raise ValueError('Parent provenance')
        if g.get('root_verified_fit_parent_row_excluded') is not True or g.get('root_verified_query_parent_excluded') is not True:raise ValueError('Parent indirect root verification')
        decoder=load(R/'service_objective/teacher_adapter.py','_selective');y=decoder.selective_targets(R/'data/dataset.npz',len(x),tr.tolist())
        if not np.isnan(y[va]).all() or not np.isfinite(y[tr]).all():raise ValueError('Outer boundary')
        if len(a)!=1100 or len(b)!=276 or len(tr)!=1376 or len(va)!=689:raise ValueError('Canonical bounded supports')
        selected,final=worker.learning_calls(StagePersistProxy(module,directory,state),dict(arm=arm),x,y,parents,names,indices,2026100301,callback=callback)
        write(directory/'CURVES.json',dict(selection=selected['curves'],refit=final['curves']));write(directory/'DIAGNOSTICS.json',dict(selection=selected['diagnostics'],refit=final['diagnostics'],selected_settings=selected['selected_settings']))
        count=sum(v['diagnostics']['actual_passes'] for v in (selected,final));steps=sum(v['diagnostics']['optimizer_updates'] for v in (selected,final));primary=sum(v['diagnostics']['training_primary_VJPs'] for v in (selected,final));weightsteps=sum(v['diagnostics']['weight_optimizer_updates'] for v in (selected,final));weightvjps=sum(v['diagnostics']['training_weight_VJPs'] for v in (selected,final));vjps=primary+weightvjps
        if count>64 or steps>64 or weightsteps>128 or vjps>192 or primary!=steps or weightvjps!=weightsteps:raise ValueError('Finite source arm64supervised128weight192VJPs')
        reference=float(np.abs(parents['selection_valid_pred'][:,1]-y[b,1]).mean())
        reported=selected['curves'][0]['selection_time_mae_min'];tol=32*np.finfo(np.float64).eps*max(1.,abs(reference))
        if abs(reference-reported)>tol or not np.array_equal(final['prediction'][:,0],parents['valid_pred'][:,0]):raise ValueError('Initialparent metric/Iron identity')
        for result,fit in ((selected,a),(final,tr)):
            expected=module.Prep(x[fit],names).state()
            if result['model'].prep.state()!=expected or result['diagnostics']['fit_rows']!=len(fit) or result['model'].center!=float(np.median(y[fit,1])) or result['model'].scale!=max(float(np.median(abs(y[fit,1]-np.median(y[fit,1])))),1e-6):raise ValueError('Ownfit prep/center/MAD reconstruction')
        write(directory/'FIT_COMPLETE.json',dict(status='BOTH_STAGES_PERSISTED_COLD_PENDING',arm=arm,actual_fit_calls=2,actual_passes=count,optimizer_updates=steps,weight_optimizer_updates=weightsteps,training_primary_VJPs=primary,training_weight_VJPs=weightvjps,training_loss_vjps=vjps,selected_settings=selected['selected_settings'],outer_scored=False,outer_labels_decoded=False,convergence_proved=False))
        verify_persisted(directory);gate();import psutil
        process=psutil.Process();write(directory/'FIT_ONLY_REPORT.json',dict(status='FITS_PERSISTED_COLD_NOT_ATTEMPTED',actual_fit_calls=2,actual_passes=count,optimizer_updates=steps,weight_optimizer_updates=weightsteps,training_primary_VJPs=primary,training_weight_VJPs=weightvjps,training_loss_vjps=vjps,seconds=time.monotonic()-start,peak_rss_gib=getattr(process.memory_info(),'peak_wset',process.memory_info().rss)/2**30,resources=guard.report(),identity=identity(),automatic_fit_retry=False))
        state['phase']='fit_complete_return';return
    except BaseException as error:record_failure(directory,state,guard,error);raise
def resume_cold(arm):
    gate();guard=new_guard();guard.admission();directory=H/'PRIVATE'/arm
    if not (directory/'FIT_COMPLETE.json').exists():raise ValueError('Both stages must be persisted; no fit recovery')
    verify_persisted(directory)
    original=json.loads((directory/'START.json').read_text(encoding='utf-8'))
    if not attempts.inspect_identity(original,process_lookup)['exited']:raise RuntimeError('Original same-arm worker still live; resume rejected')
    try:token=attempts.acquire_lock(directory,identity(),process_lookup)
    except RuntimeError as e:raise resources.ResourceDeferred('Same-arm resume mutex: '+str(e))
    state=dict(phase='cold',completed_stages=['selection','refit'])
    try:
        wrapper=load(SCI,'_zero_fit_cold_resume');module=wrapper._backend();exclusive_start(directory/('COLD_RESUME_'+str(time.time_ns())+'.json'),identity())
        cold=finish_cold(module,directory,guard);report=json.loads((directory/'FIT_COMPLETE.json').read_text(encoding='utf-8'));report.update(status='COMPLETE_AFTER_ZERO_FIT_COLD_RESUME',cold=cold,resources=guard.report(),identity=identity(),new_fit_calls=0);write(directory/'REPORT.json',report)
    except BaseException as error:record_failure(directory,state,guard,error);raise
    finally:attempts.release_lock(directory,token)
def pair():
    if (H/'PAIR_START.json').exists() or any((H/'PRIVATE'/a/'START.json').exists() for a in ('uniform','decorrelated')):raise RuntimeError('Existing pair/arm start; no duplicate pair')
    gate();guard=new_guard();guard.admission();exclusive_start(H/'PAIR_START.json',identity());pending=['uniform','decorrelated'];running={};results={}
    while pending or running:
        if pending:
            try:
                gate()
                arm=pending[0];cmd=[sys.executable,'-X','utf8','-B',str(H/'run.py'),'--fit-arm',arm,'--reservation-token','{reservation_token}']
                import psutil
                count=os.cpu_count() or 1
                scheduler=reservations.Launcher(R/'OWNED_START_RESERVATIONS',process_lookup,lambda:(free(),psutil.cpu_percent(interval=.15)/100*count),identity())
                logs=[]
                def start_fit(command):
                    log=(H/(arm+'.log')).open('x',encoding='utf-8');logs.append(log)
                    return subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                try:
                    child,reservation=scheduler.launch(cmd,H/'PRIVATE'/arm/'START.json',sha(__file__),sha(SCI),start_fit,budget=1.4)
                except BaseException:
                    for opened in logs:opened.close()
                    raise
                log=logs[0]
                cmd=reservation['cmdline'];pending.pop(0);running[arm]=(child,log);write(H/(arm+'_RESERVATION.json'),reservation);launch_receipt(child,cmd,H/(arm+'_LAUNCH.json'))
            except (resources.ResourceDeferred,reservations.Deferred):
                if not running:break
        for arm,(child,log) in list(running.items()):
            code=child.poll()
            if code is not None:log.close();del running[arm];results[arm]=dict(exit_code=code)
        if running:time.sleep(.5)
    reports=[]
    for arm in ('uniform','decorrelated'):
        p=H/'PRIVATE'/arm/'FIT_COMPLETE.json'
        if p.exists():reports.append(json.loads(p.read_text(encoding='utf-8')))
    if sum(v['actual_fit_calls'] for v in reports)>4 or sum(v['optimizer_updates'] for v in reports)>128 or sum(v['weight_optimizer_updates'] for v in reports)>256 or sum(v['training_loss_vjps'] for v in reports)>384:raise ValueError('Finite source pair4fits128supervised256weight384VJPs')
    pair_qualified=None
    if len(reports)==2:
        stage_diagnostics=[json.loads((H/'PRIVATE'/arm/(stage+'_QUALIFIED_DIAGNOSTICS.json')).read_text('utf-8')) for arm in ('uniform','decorrelated') for stage in ('selection','refit')]
        pair_qualified=qualification.qualify_pair(stage_diagnostics);write(H/'PAIR_QUALIFIED_COUNTERS.json',pair_qualified)
    # Both finite fitting children must have exited before any cold-finalization child.
    # No fits are repeated: --resume-cold requires original worker exit/persisted receipts.
    if not pending and len(results)==2 and all(v['exit_code']==0 for v in results.values()):
        for arm in ('uniform','decorrelated'):
            try:
                gate();guard.admission(additional=1,minimum_gib=5.9)
                cmd=[sys.executable,'-X','utf8','-B',str(H/'run.py'),'--resume-cold',arm]
                child=subprocess.Popen(cmd,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0));launch_receipt(child,cmd,H/(arm+'_COLD_FINALIZATION_LAUNCH.json'));results[arm]['cold_exit_code']=child.wait()
                if results[arm]['cold_exit_code']!=0:break
            except resources.ResourceDeferred:
                results[arm]['cold_deferred_before_launch']=True;break
    complete=not pending and len(results)==2 and all(v['exit_code']==0 and v.get('cold_exit_code')==0 for v in results.values());write(H/'PAIR_REPORT.json',dict(status='COMPLETE_PAIRED_INTERNAL_ENGINEERING' if complete else 'INCOMPLETE_OR_DEFERRED_NO_RETRAIN',results=results,pending=pending,persisted_fit_reports=reports,qualified_pair_counters=pair_qualified,resources=guard.report(),identity=identity(),outer_scored=False,official_gain_established=False))

def main():
    if len(sys.argv)==5 and sys.argv[1]=='--cold':
        gate();guard=new_guard()
        directory=pathlib.Path(sys.argv[2]).resolve();label=sys.argv[3];attempt_name=sys.argv[4]
        if not directory.is_relative_to((H/'PRIVATE').resolve()) or label not in ('selected','selection_terminal','refit','refit_terminal'):raise ValueError('Cold scope')
        attempt=(directory/(label+'_COLD_ATTEMPTS')/attempt_name).resolve()
        if not attempt.is_relative_to((directory/(label+'_COLD_ATTEMPTS')).resolve()) or not attempt.name.startswith('attempt_') or not (attempt/'INTENT.json').exists():raise ValueError('Unique cold attempt scope')
        verify_persisted(directory);exclusive_start(attempt/'START.json',identity())
        # The actual cold child owns this kernel lock throughout heavy imports,
        # model loading, prediction and output/receipt. Parent metadata locks
        # cannot grant execution when an orphaned cold child is still alive.
        try:held_execution=execution.acquire(R)
        except execution.ExecutionBusy as e:
            write_failure_preserved(attempt,dict(status='DEFERRED_GLOBAL_EXECUTION_MUTEX',error=repr(e),identity=identity(),resources=guard.report(),numerical_imports_attempted=False,new_fit_calls=0));sys.exit(75)
        try:
            guard.admission(additional=1,minimum_gib=5.9)
            wrapper=load(SCI,'_cold_original_preimport');module=wrapper._backend();np=module.np
            guard.check()
            with np.load(directory/(label+'_INPUT.npz'),allow_pickle=False) as z:
                if set(z.files)!={'X','parent'}:raise ValueError('Cold target-free')
                prediction=module.Model.load(directory/(label+'.pt')).predict(z['X'],z['parent'])
            guard.check();np.save(attempt/'FRESH.npy',prediction);gate();write(attempt/'RECEIPT.json',dict(attempt_id=attempt.name,identity=identity(),resources=guard.report(),target_free=True,new_fit_calls=0,output_sha256=sha(attempt/'FRESH.npy'),input_sha256=sha(directory/(label+'_INPUT.npz')),model_sha256=sha(directory/(label+'.pt'))))
        except BaseException as e:
            write_failure_preserved(attempt,dict(error=repr(e),identity=identity(),resources=guard.report(),new_fit_calls=0))
            if isinstance(e,resources.ResourceDeferred):sys.exit(75)
            raise
        finally:held_execution.close()
        return
    if len(sys.argv)==5 and sys.argv[1]=='--fit-arm' and sys.argv[3]=='--reservation-token' and sys.argv[2] in ('uniform','decorrelated'):actual_arm(sys.argv[2]);return
    if len(sys.argv)==3 and sys.argv[1]=='--resume-cold' and sys.argv[2] in ('uniform','decorrelated'):resume_cold(sys.argv[2]);return
    if len(sys.argv)==2 and sys.argv[1]=='--preflight':
        gate();ram=free()
        if ram<5.9:raise MemoryError('Stdlib preflight RAM below5.9')
        print(json.dumps(dict(status='SOURCE_INPUT_GATE_STDLIB_PREFLIGHT_PASS',helper_sha256=sha(__file__),main_sha256=sha(SCI),available_GiB=ram,actual_fit_calls=0,numeric_imports=0,dynamic_CPU_admission='Deferred to actual child admission')));return
    if len(sys.argv)==2 and sys.argv[1]=='--pair':pair();return
    raise ValueError('Explicit root-gated mode required; no launch by default')
if __name__=='__main__':main()
