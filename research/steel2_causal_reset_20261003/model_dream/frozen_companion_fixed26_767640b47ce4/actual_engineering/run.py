"""Root-gated physical-companion helper; bounded parallel fits then sequential zero-fit cold."""
import os,sys,ctypes,pathlib,hashlib,json,importlib.util,subprocess,time,traceback,uuid
sys.dont_write_bytecode=True
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
H=pathlib.Path(__file__).resolve().parent;P=H.parent;R=P.parents[1]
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
resources=load(H/'resource_guard.py','_resources')
attempts=load(H/'cold_attempts.py','_cold_attempt_identities')
execution=load(H/'execution_mutex.py','_child_execution_mutex')
reservations=load(H/'reservations.py','_owned_profile_reservations')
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
    return dict(pid=p.pid,create_time=p.create_time(),executable=p.exe(),cmdline=p.cmdline(),argv=list(sys.argv),source_sha256=sha(P/'source.py'),main_sha256=sha(P/'main.py'),helper_sha256=sha(__file__),resource_sha256=sha(H/'resource_guard.py'))
def exclusive_start(path,receipt):
    with pathlib.Path(path).open('x',encoding='utf-8') as f:json.dump(receipt,f,indent=2)
def new_guard():
    import psutil
    count=os.cpu_count() or 1
    return resources.PeriodicGuard(free,lambda:psutil.cpu_percent(interval=.15)/100*count,count,period=1.)
def gate():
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
    required={'source.py','main.py','adapter/main.py','PROPOSAL.json','PROTOCOL.md','HISTORY_BINDINGS.json','GENERATED_REPORT.json','actual_engineering/run.py','actual_engineering/reservations.py','actual_engineering/audit_dev1_parent.py','actual_engineering/resource_guard.py','actual_engineering/cold_attempts.py','actual_engineering/execution_mutex.py','actual_engineering/GENERATED_REPORT.json'}
    needed={'data/dataset.npz','data/protocol.json','data/parents_w07/dev1/predictions.npz','data/parents_w07/dev1/metadata.json','worker_template.py','service_objective/teacher_adapter.py'}
    if not required.issubset(g['source_files']) or not needed.issubset(g['input_bindings']):raise ValueError('Incomplete gate')
    for rel,expected in g.get('audit_bindings',{}).items():
        target=(R/rel).resolve()
        if not target.is_relative_to(R.resolve()) or sha(target)!=expected:raise ValueError('Audit drift '+rel)
    auditrel=str((H/'DEV1_PARENT_BOUNDARY_AUDIT.json').relative_to(R)).replace('\\','/')
    if auditrel not in g.get('audit_bindings',{}):raise ValueError('Dev1 full parent audit required')
    audit=json.loads((H/'DEV1_PARENT_BOUNDARY_AUDIT.json').read_text('utf-8'))
    if audit['status']!='ROOT_METADATA_BOUNDARY_VERIFIED' or audit['failed'] or audit['check_count']!=4680 or audit['metadata_sha256']!=g['input_bindings']['data/parents_w07/dev1/metadata.json'] or audit['parent_recipe_hash']!=g['parent_recipe_hash'] or audit['auditor_sha256']!=sha(H/'audit_dev1_parent.py'):raise ValueError('Dev1 metadata/ancestor boundary')
    profilepath=R/'reviews/PHYSICAL_COMPANION_MEASURED_RESOURCE_PROFILE_V3.json'
    if sha(profilepath)!='115dd0650c6346a6bc189094c30afc7c7327c6f2e3789be2acc1cb00ab818a5d':raise ValueError('Root profile changed')
    profile=json.loads(profilepath.read_text('utf-8'))
    if profile['status']!='ROOT_APPROVED_MEASURED_FINITE_SAME_GRAPH_RESOURCE_PROFILE' or profile['graph_sha256']!=sha(P/'source.py') or profile['backend_sha256']!=sha(P/'adapter/main.py') or profile['worker_budget_gib']!=.7 or profile['max_fit_rows']!=1377:raise ValueError('Profile graph/rows')
    if profile['canonical_dev1_metadata_sha256']!=g['input_bindings']['data/parents_w07/dev1/metadata.json'] or profile['canonical_dev1_stage_rows']!={'selection_fit':1101,'inner':276,'refit':1377,'outer_X':688}:raise ValueError('Profile dev1metadata/stagebinding')
    for rel,digest in profile['evidence_sha256'].items():
        if sha(R/rel)!=digest:raise ValueError('Measured report drift')
    return g
def fixed_probe_diagnostics(module,model,fit_x):
    # Fit-X/support labels only, fixed parameters/normalizer; no target metrics.
    torch=module.torch;net=model.net;net.eval();n=min(8,len(fit_x));q=torch.from_numpy(model.prep.transform(fit_x[:n]));memory=torch.from_numpy(model.memory);labels=torch.from_numpy(model.labels);mask=torch.arange(len(memory))[None,:]==torch.arange(n)[:,None]
    original_flag=net.auxiliary_shared_gradient;original_transfer=net.transfer.forward;original_label=net.label.forward
    def gap(a,b):return dict(mean_abs_min=float((a-b).abs().mean())*model.scale,max_abs_min=float((a-b).abs().max())*model.scale)
    try:
        with torch.no_grad():
            baseline=net(q,memory,labels,mask);net.auxiliary_shared_gradient=not original_flag;toggle=net(q,memory,labels,mask);net.auxiliary_shared_gradient=original_flag
            permuted=net(q,memory,labels.flip(0),mask)
            net.transfer.forward=lambda v:torch.zeros_like(v);no_transfer=net(q,memory,labels,mask)
            net.label.forward=lambda v:torch.zeros((*v.shape[:-1],net.label.out_features),dtype=v.dtype,device=v.device);query_only=net(q,memory,labels,mask)
    finally:
        net.auxiliary_shared_gradient=original_flag;net.transfer.forward=original_transfer;net.label.forward=original_label
    return dict(epoch=model.epoch,fit_probe_rows=n,fit_support_rows=len(memory),fixed_parameters=True,fixed_normalizer=True,fit_support_self_excluded=True,training_detach_flag_serving_toggle=gap(baseline,toggle),legal_fit_label_reverse_permutation=gap(baseline,permuted),zero_transfer=gap(baseline,no_transfer),zero_label_transfer_query_bypass=gap(baseline,query_only),no_additional_fit=True,no_query_labels=True,no_checkpoint_reselection=True,scope='Companion is training-only; toggle serving gap must zero. Association reversal changes weighted marginals; reliance, not accuracy/causal benefit.')
def persist_stage(module,result,directory,stage,query_x,query_parent,fit_x=None):
    np=module.np
    write(directory/(stage+'_CURVES.json'),result['curves']);write(directory/(stage+'_DIAGNOSTICS.json'),result['diagnostics']);write(directory/(stage+'_SETTINGS.json'),result['selected_settings'])
    names=('selected','selection_terminal') if stage=='selection' else ('refit','refit_terminal')
    for name,model in zip(names,(result['model'],result['terminal_model'])):
        model.save(directory/(name+'.pt'));np.savez(directory/(name+'_INPUT.npz'),X=query_x,parent=query_parent);np.save(directory/(name+'_EXPECTED.npy'),model.predict(query_x,query_parent))
    files=[stage+'_CURVES.json',stage+'_DIAGNOSTICS.json',stage+'_SETTINGS.json']+[name+suffix for name in names for suffix in ('.pt','_INPUT.npz','_EXPECTED.npy')]
    write(directory/(stage+'_PERSISTED.json'),dict(status='SUCCESSFUL_STAGE_PERSISTED',stage=stage,models=list(names),cold_attempted=False,file_sha256={name:sha(directory/name) for name in files}))
    if fit_x is not None:
        write(directory/(stage+'_FIXED_PROBE.json'),{name:fixed_probe_diagnostics(module,model,fit_x) for name,model in zip(names,(result['model'],result['terminal_model']))})
class StagePersistProxy:
    def __init__(self,module,directory,state):self.module=module;self.directory=directory;self.state=state
    def fit_predict(self,*args,**kwargs):
        stage='selection' if kwargs.get('selection_y') is not None else 'refit';self.state['phase']=stage
        result=self.module.fit_predict(*args,**kwargs);self.state.setdefault('learner_returned_stages',[]).append(stage);self.state['phase']=stage+'_persist'
        # Count stage as persisted before optional no-fit diagnostics, so an
        # auxiliary diagnostic failure cannot erase successful learner evidence.
        persist_stage(self.module,result,self.directory,stage,args[4],args[5]);self.state['completed_stages'].append(stage)
        self.state['phase']=stage+'_fixed_probe';write(self.directory/(stage+'_FIXED_PROBE.json'),{name:fixed_probe_diagnostics(self.module,model,args[1]) for name,model in zip(('selected','selection_terminal') if stage=='selection' else ('refit','refit_terminal'),(result['model'],result['terminal_model']))});self.state['phase']=stage+'_complete'
        return result
def launch_receipt(child,cmd,destination):
    import psutil
    p=psutil.Process(child.pid)
    write(destination,dict(pid=p.pid,create_time=p.create_time(),executable=p.exe(),cmdline=p.cmdline(),argv=cmd,source_sha256=sha(P/'source.py'),helper_sha256=sha(__file__)))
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
    if receipt['identity']['helper_sha256']!=sha(__file__) or receipt['identity']['source_sha256']!=sha(P/'source.py') or receipt['identity']['main_sha256']!=sha(P/'main.py'):raise ValueError('Cold identity/source drift')
    if receipt.get('attempt_id')!=attempt.name or receipt.get('output_sha256')!=sha(fresh_path) or receipt.get('input_sha256')!=sha(directory/(label+'_INPUT.npz')) or receipt.get('model_sha256')!=sha(directory/(label+'.pt')):raise ValueError('Fresh attempt input/model/output receipt mismatch')
    fresh=np.load(fresh_path,allow_pickle=False)
    if not np.array_equal(same,expected) or not np.array_equal(fresh,expected):raise ValueError(label+' same-order cold mismatch')
    perm=np.arange(len(x))[::-1];reorder=model.predict(x[perm],parent[perm])[np.argsort(perm)];np.save(directory/(label+'_REORDERED.npy'),reorder);guard.check()
    scale=max(1.,model.scale,float(np.abs(expected).max(initial=0)),float(np.abs(parent).max(initial=0)));tolerance=float(32*np.finfo(np.float32).eps*scale);error=float(np.abs(reorder-expected).max(initial=0))
    if error>tolerance:raise ValueError(label+' roworder compatibility failed')
    return dict(same_order_same_cold_exact=True,same_order_fresh_cold_exact=True,row_reorder_maxabs=error,row_reorder_atol=tolerance,row_reorder_criterion='Unchanged32float32eps physical-scale compatibility; not roworder bitwise')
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
                if len(found)!=1 or found[0]['token']!=sys.argv[-1] or not reservations.same(found[0]['identity'],me) or found[0]['helper_sha256']!=sha(__file__) or found[0]['source_sha256']!=sha(P/'source.py'):raise ValueError('Worker launch reservation drift')
                return
        if time.monotonic()>=deadline:raise ValueError('No exact root-owned launch reservation; no fit')
        time.sleep(.05)

def actual_arm(arm,finalize_cold=False):
    g=gate();verify_launch_reservation();guard=new_guard();guard.admission()
    directory=H/'PRIVATE'/arm
    if (directory/'START.json').exists() or (directory/'FIT_COMPLETE.json').exists():raise RuntimeError('Existing arm record; automatic fit retry prohibited')
    # Original main pre-numeric5.9GiB guard executes before numerical imports.
    module=load(P/'main.py','_original_adapter');np=module.np
    worker=load(R/'worker_template.py','_original_worker');directory=H/'PRIVATE'/arm;directory.mkdir(parents=True,exist_ok=True);exclusive_start(directory/'START.json',identity());start=time.monotonic();state=dict(phase='input',completed_stages=[])
    try:
        def callback():
            guard.check()
            if (R/'STOP').exists() or (H/'STOP').exists():raise RuntimeError('Owned STOP')
        with np.load(R/'data/dataset.npz',allow_pickle=False) as z:x=z['X'].astype(float);names=z['names'].tolist()
        with np.load(R/'data/parents_w07/dev1/predictions.npz',allow_pickle=False) as z:
            indices={k:z[k].astype(int) for k in ('selection_train_idx','selection_valid_idx','train_idx','valid_idx')};parents={k:z[k].copy() for k in ('selection_train_oof','selection_valid_pred','train_oof','valid_pred')}
        a,b,tr,va=[indices[k] for k in ('selection_train_idx','selection_valid_idx','train_idx','valid_idx')]
        if any(len(np.unique(v))!=len(v) or (v<0).any() or (v>=len(x)).any() for v in indices.values()) or np.intersect1d(a,b).size or np.intersect1d(tr,va).size or not np.array_equal(np.sort(np.r_[a,b]),np.sort(tr)):raise ValueError('Partition')
        meta=json.loads((R/'data/parents_w07/dev1/metadata.json').read_text(encoding='utf-8-sig'))
        if meta.get('full_training_weights_used') is not False or meta['parent_recipe_hash']!=g['parent_recipe_hash']:raise ValueError('Parent provenance')
        if g.get('root_verified_fit_parent_row_excluded') is not True or g.get('root_verified_query_parent_excluded') is not True:raise ValueError('Parent indirect root verification')
        decoder=load(R/'service_objective/teacher_adapter.py','_selective');y=decoder.selective_targets(R/'data/dataset.npz',len(x),tr.tolist())
        if not np.isnan(y[va]).all() or not np.isfinite(y[tr]).all():raise ValueError('Outer boundary')
        if len(a)!=1101 or len(b)!=276 or len(tr)!=1377 or len(va)!=688:raise ValueError('Canonical dev1 rows')
        selected,final=worker.learning_calls(StagePersistProxy(module,directory,state),dict(arm=arm),x,y,parents,names,indices,2026100307,callback=callback)
        write(directory/'CURVES.json',dict(selection=selected['curves'],refit=final['curves']));write(directory/'DIAGNOSTICS.json',dict(selection=selected['diagnostics'],refit=final['diagnostics'],selected_settings=selected['selected_settings']))
        count=sum(v['diagnostics']['actual_passes'] for v in (selected,final));steps=sum(v['diagnostics']['optimizer_updates'] for v in (selected,final))
        if count!=52 or steps!=520 or any(v['selected_settings']['epochs']!=26 or v['diagnostics']['actual_passes']!=26 for v in (selected,final)):raise ValueError('Fixed26 arm budget')
        if abs(selected['curves'][0]['selection_time_mae_min']-float(np.abs(parents['selection_valid_pred'][:,1]-y[b,1]).mean()))>1e-12 or not np.array_equal(final['prediction'][:,0],parents['valid_pred'][:,0]):raise ValueError('Epoch0/Iron')
        for result,fit in ((selected,a),(final,tr)):
            if result['model'].prep.fingerprint()!=module.Prep(x[fit],names).fingerprint() or result['diagnostics']['memory_rows']!=len(fit):raise ValueError('Own-fit reconstruction')
        write(directory/'FIT_COMPLETE.json',dict(status='BOTH_STAGES_PERSISTED_COLD_PENDING',arm=arm,actual_passes=count,optimizer_updates=steps,selected_settings=selected['selected_settings'],initial_parameter_sha256=selected['diagnostics']['initial_parameter_sha256'],permutation_hashes=selected['diagnostics']['permutation_hashes'],outer_scored=False,outer_labels_decoded=False,convergence_proved=False))
        if not finalize_cold:
            verify_persisted(directory);gate();import psutil
            process=psutil.Process();write(directory/'FIT_ONLY_REPORT.json',dict(status='FITS_PERSISTED_COLD_NOT_ATTEMPTED',actual_passes=count,optimizer_updates=steps,seconds=time.monotonic()-start,peak_rss_gib=getattr(process.memory_info(),'peak_wset',process.memory_info().rss)/2**30,resources=guard.report(),identity=identity(),automatic_fit_retry=False))
            state['phase']='fit_complete_return';return
        state['phase']='cold';cold=finish_cold(module,directory,guard);gate();import psutil
        process=psutil.Process();report=json.loads((directory/'FIT_COMPLETE.json').read_text(encoding='utf-8'));report.update(status='COMPLETE_INTERNAL_PAIR_ARM_LOCAL_ONLY',cold=cold,resources=guard.report(),seconds=time.monotonic()-start,peak_rss_gib=getattr(process.memory_info(),'peak_wset',process.memory_info().rss)/2**30,identity=identity());write(directory/'REPORT.json',report)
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
        module=load(P/'main.py','_zero_fit_cold_resume');exclusive_start(directory/('COLD_RESUME_'+str(time.time_ns())+'.json'),identity())
        cold=finish_cold(module,directory,guard);report=json.loads((directory/'FIT_COMPLETE.json').read_text(encoding='utf-8'));report.update(status='COMPLETE_AFTER_ZERO_FIT_COLD_RESUME',cold=cold,resources=guard.report(),identity=identity(),new_fit_calls=0);write(directory/'REPORT.json',report)
    except BaseException as error:record_failure(directory,state,guard,error);raise
    finally:attempts.release_lock(directory,token)
def pair():
    if (H/'PAIR_START.json').exists() or any((H/'PRIVATE'/a/'START.json').exists() for a in ('detached_companion','shared_companion')):raise RuntimeError('Existing pair/arm start; no duplicate pair')
    gate();guard=new_guard();guard.admission();exclusive_start(H/'PAIR_START.json',identity());pending=['detached_companion','shared_companion'];running={};results={}
    while pending or running:
        if pending:
            try:
                gate()
                arm=pending[0];cmd=[sys.executable,'-X','utf8','-B',str(H/'run.py'),'--fit-arm',arm,'--reservation-token','{reservation_token}']
                import psutil
                count=os.cpu_count() or 1
                scheduler=reservations.Launcher(R/'OWNED_START_RESERVATIONS',process_lookup,lambda:(free(),psutil.cpu_percent(interval=.15)/100*count),identity())
                log=(H/(arm+'.log')).open('w',encoding='utf-8')
                try:
                    child,reservation=scheduler.launch(cmd,H/'PRIVATE'/arm/'START.json',sha(__file__),sha(P/'source.py'),lambda command:subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)))
                except BaseException:log.close();raise
                cmd=reservation['cmdline'];pending.pop(0);running[arm]=(child,log);write(H/(arm+'_RESERVATION.json'),reservation);launch_receipt(child,cmd,H/(arm+'_LAUNCH.json'))
            except (resources.ResourceDeferred,reservations.Deferred):
                if not running:break
        for arm,(child,log) in list(running.items()):
            code=child.poll()
            if code is not None:log.close();del running[arm];results[arm]=dict(exit_code=code)
        if running:time.sleep(.5)
    # Both finite fitting children must have exited before any cold-finalization child.
    # No fits are repeated: --resume-cold requires original worker exit/persisted receipts.
    if not pending and len(results)==2 and all(v['exit_code']==0 for v in results.values()):
        for arm in ('detached_companion','shared_companion'):
            try:
                gate();guard.admission(additional=1,minimum_gib=5.9)
                cmd=[sys.executable,'-X','utf8','-B',str(H/'run.py'),'--resume-cold',arm]
                child=subprocess.Popen(cmd,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0));launch_receipt(child,cmd,H/(arm+'_COLD_FINALIZATION_LAUNCH.json'));results[arm]['cold_exit_code']=child.wait()
                if results[arm]['cold_exit_code']!=0:break
            except resources.ResourceDeferred:
                results[arm]['cold_deferred_before_launch']=True;break
    reports=[]
    for arm in ('detached_companion','shared_companion'):
        p=H/'PRIVATE'/arm/'FIT_COMPLETE.json'
        if p.exists():reports.append(json.loads(p.read_text(encoding='utf-8')))
    if sum(v['actual_passes'] for v in reports)>104 or sum(v['optimizer_updates'] for v in reports)>1040:raise ValueError('Fixed pair cap')
    if len(reports)==2:
        n=min(len(v['permutation_hashes']) for v in reports)
        if reports[0]['initial_parameter_sha256']!=reports[1]['initial_parameter_sha256'] or reports[0]['permutation_hashes'][:n]!=reports[1]['permutation_hashes'][:n]:raise ValueError('Common init/prefix')
    complete=not pending and len(results)==2 and all(v['exit_code']==0 and v.get('cold_exit_code')==0 for v in results.values());write(H/'PAIR_REPORT.json',dict(status='COMPLETE_PAIRED_INTERNAL_ENGINEERING' if complete else 'INCOMPLETE_OR_DEFERRED_NO_RETRAIN',results=results,pending=pending,persisted_fit_reports=reports,resources=guard.report(),identity=identity(),outer_scored=False,official_gain_established=False))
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
        try:held_execution=execution.acquire(H)
        except execution.ExecutionBusy as e:
            write(attempt/'FAILURE.json',dict(status='DEFERRED_GLOBAL_EXECUTION_MUTEX',error=repr(e),identity=identity(),resources=guard.report(),numerical_imports_attempted=False,new_fit_calls=0));sys.exit(75)
        try:
            guard.admission(additional=1,minimum_gib=5.9)
            module=load(P/'main.py','_cold_original_preimport');np=module.np
            guard.check()
            with np.load(directory/(label+'_INPUT.npz'),allow_pickle=False) as z:
                if set(z.files)!={'X','parent'}:raise ValueError('Cold target-free')
                prediction=module.Model.load(directory/(label+'.pt')).predict(z['X'],z['parent'])
            guard.check();np.save(attempt/'FRESH.npy',prediction);gate();write(attempt/'RECEIPT.json',dict(attempt_id=attempt.name,identity=identity(),resources=guard.report(),target_free=True,new_fit_calls=0,output_sha256=sha(attempt/'FRESH.npy'),input_sha256=sha(directory/(label+'_INPUT.npz')),model_sha256=sha(directory/(label+'.pt'))))
        except BaseException as e:
            write(attempt/'FAILURE.json',dict(error=repr(e),identity=identity(),resources=guard.report(),new_fit_calls=0))
            if isinstance(e,resources.ResourceDeferred):sys.exit(75)
            raise
        finally:held_execution.close()
        return
    if len(sys.argv)==5 and sys.argv[3]=='--reservation-token' and sys.argv[1]=='--fit-arm' and sys.argv[2] in ('detached_companion','shared_companion'):actual_arm(sys.argv[2],finalize_cold=False);return
    if len(sys.argv)==3 and sys.argv[1]=='--resume-cold' and sys.argv[2] in ('detached_companion','shared_companion'):resume_cold(sys.argv[2]);return
    if len(sys.argv)==2 and sys.argv[1]=='--pair':pair();return
    raise ValueError('Explicit root-gated mode required; no launch by default')
if __name__=='__main__':main()
