"""One dev0 paired cold-two-target internal run; explicit root helper gate required.

Original worker selection/own-refit, train-only target decoder, no outer score.
Budget four fits and at most720 training epochs. No repeated synthetic run.
"""
import os,sys
sys.dont_write_bytecode=True
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import copy,ctypes,hashlib,importlib.util,json,pathlib,subprocess,time,traceback,types
HERE=pathlib.Path(__file__).resolve().parent;SOURCE=HERE.parent;ROOT=SOURCE.parents[1]
MODULE_HASH='c65ed2a285263747e552b06a1e5cb187b8ae0d2ccf2ebeaacac2ebda06c8cc5a'
SEED=2026100301
CONFIG=dict(width=48,max_epochs=180,patience=25,batch_size=128,lr=.001,weight_decay=.001)
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def write(name,v):(HERE/name).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def free():
    class S(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ('total','available','page','available_page','virtual','available_virtual','extended')]
    s=S();s.length=ctypes.sizeof(s)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)):raise OSError('RAM query')
    return s.available/2**30
def load(p,name):
    s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def resource_plan(cores,busy_percent,ram_gib,needed=1):
    if type(cores) is not int or cores<3 or not 0<=busy_percent<=100 or needed!=1:raise ValueError('Admission domain')
    cap=min(20,cores-2);busy=cores*busy_percent/100
    record=dict(logical_cores=cores,cpu_busy_percent=float(busy_percent),estimated_busy_cores=busy,core_cap=cap,reserved_logical_cores=2,new_native_workers=1,available_gib=ram_gib,native_threads=1)
    if ram_gib<5.9 or busy+needed>cap:raise RuntimeError('DEFERRED_CPU_OR_RAM '+json.dumps(record))
    return record

def cpu_admission(label,psutil_module):
    if (ROOT/'STOP').exists() or (SOURCE/'STOP').exists() or (HERE/'STOP').exists():raise RuntimeError('Owned or root STOP')
    r=resource_plan(psutil_module.cpu_count(logical=True),psutil_module.cpu_percent(interval=.5),free())
    r.update(phase=label,time_unix=time.time(),mode='sampled whole-machine busy+one<=min20,cores-2; no wait/retry')
    write(label+'_ADMISSION.json',r);return r

def exclusive_marker(path,identity):
    # Never reclaim/reset a marker based on PID liveness. Root handles review.
    with pathlib.Path(path).open('x',encoding='utf-8') as f:json.dump(identity,f,indent=2,allow_nan=False)

def stage_budget(phases,phase,total):
    if phase not in ('selection','refit') or phase in phases or total>=4:raise ValueError('Finite exclusive stage budget')
    return total+1

def main():
    initial=free()
    if initial<5.9:raise RuntimeError('DEFERRED_PREIMPORT_RAM '+str(initial))
    gp=ROOT/'reviews/CROSS_TARGET_EXCHANGE_SOURCE_ROOT_REVIEW.json';gate=json.loads(gp.read_text('utf-8'))
    if gate.get('status')!='ROOT_SOURCE_APPROVED_FOR_ONE_PAIRED_INTERNAL_ENGINEERING' or gate.get('actual_training_authorized') is not True:raise ValueError('Root actual helper approval absent')
    if gate.get('engineering_helper_sha256')!=sha(HERE/'run.py'):raise ValueError('Root helper hash gate')
    for name,h in gate['source_files'].items():
        if sha(SOURCE/name)!=h:raise ValueError('Gated source drift '+name)
    if sha(SOURCE/'cross_target_exchange.py')!=MODULE_HASH:raise ValueError('Model source drift')
    bindings={ROOT/'worker_template.py':'b59f109a5a4bbf8d947f1f24ed8f9ced4b77912bb5bf897802e7783ef14faa51',ROOT/'data/dataset.npz':'bb67ba7d846f9f0cd8fb3930b02cdab968a2c7f022ff322d5d8fb2a1d9d28841',ROOT/'data/protocol.json':'f95e0375746ebe7ab5c9f0f6e8837eafcadb4bad50f272b4ee31bba1a7227abd',ROOT/'data/parents_w07/dev0/predictions.npz':'359dd541c0391db5c7c445bae4ca0ef0248e9d73e55cce2ea6db5324c7ad891e',ROOT/'data/parents_w07/dev0/metadata.json':'afb9961381bf4cd242349a34146af036590396fc15835583a988b36a54a47434',ROOT/'service_objective/teacher_adapter.py':'2b83341b84f5badb28b2e5523872ba4acc7c3df6173e8c1bc89ff5b0a1e2ee42'}
    for p,h in bindings.items():
        if sha(p)!=h:raise ValueError('Input hash drift '+str(p))
    import psutil
    me=psutil.Process();cold=len(sys.argv)>1
    if cold and (len(sys.argv)!=3 or sys.argv[1]!='--cold' or sys.argv[2] not in ('private','exchange')):raise ValueError('Cold arguments')
    identity=dict(pid=me.pid,process_create_time=me.create_time(),executable=me.exe(),command=me.cmdline(),helper_sha256=sha(HERE/'run.py'),module_sha256=MODULE_HASH,seed=SEED,config=CONFIG)
    if not cold:exclusive_marker(HERE/'START.json',identity)
    admission=cpu_admission(('fresh_'+sys.argv[2]) if cold else 'launch',psutil)
    before_import=free()
    if before_import<5.9:raise RuntimeError('DEFERRED_EXACT_PREIMPORT_RAM '+str(before_import))
    import numpy as np,torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1);mod=load(SOURCE/'cross_target_exchange.py','_cold_cross_target');me=psutil.Process()
    def rss():return me.memory_info().rss/2**30
    def peak():return getattr(me.memory_info(),'peak_wset',me.memory_info().rss)/2**30
    if len(sys.argv)>1:
        if len(sys.argv)!=3 or sys.argv[1]!='--cold' or sys.argv[2] not in ('private','exchange'):raise ValueError('Cold arguments')
        arm=sys.argv[2];m=mod.Model.load(HERE/arm/'model.pt')
        pred=m.predict(np.load(HERE/'outer_X.npy',allow_pickle=False),np.load(HERE/'outer_parent.npy',allow_pickle=False));np.save(HERE/arm/'fresh.npy',pred)
        if free()<5 or (ROOT/'STOP').exists() or (SOURCE/'STOP').exists() or (HERE/'STOP').exists():raise RuntimeError('Fresh runtime reserve or STOP')
        write(arm+'_FRESH_RESOURCE.json',dict(initial_available_gib=initial,exact_preimport_gib=before_import,final_available_gib=free(),rss_gib=rss(),peak_rss_gib=peak(),targets_loaded=False,CPU_admission=admission));return
    if (HERE/'REPORT.json').exists():raise ValueError('Never repeat an existing actual paired run')
    meta=json.loads((ROOT/'data/parents_w07/dev0/metadata.json').read_text('utf-8'))
    if meta['parent_recipe_hash']!='345de1c6df289a45cb5db7737a37c28a8c114b97ffa41a7534e4db3f074872e2' or meta.get('full_training_weights_used') is not False:raise ValueError('Illegal parent')
    with np.load(ROOT/'data/dataset.npz',allow_pickle=False) as z:x=z['X'].astype(float);names=z['names'].tolist()
    protocol=json.loads((ROOT/'data/protocol.json').read_text('utf-8'))
    if names!=protocol['feature_names'] or len(names)!=22 or len(x)!=protocol['rows']:raise ValueError('Official schema')
    with np.load(ROOT/'data/parents_w07/dev0/predictions.npz',allow_pickle=False) as z:
        indices={k:z[k].astype(int) for k in ('selection_train_idx','selection_valid_idx','train_idx','valid_idx')}
        parents={k:z[k].copy() for k in ('selection_train_oof','selection_valid_pred','train_oof','valid_pred')}
    a,b,tr,va=[indices[k] for k in ('selection_train_idx','selection_valid_idx','train_idx','valid_idx')]
    if any(len(np.unique(v))!=len(v) or (v<0).any() or (v>=len(x)).any() for v in indices.values()) or np.intersect1d(tr,va).size or np.intersect1d(a,b).size or not np.array_equal(np.sort(np.r_[a,b]),np.sort(tr)):raise ValueError('Partition boundary')
    decoder=load(ROOT/'service_objective/teacher_adapter.py','_selective_target_decoder');y=decoder.selective_targets(ROOT/'data/dataset.npz',len(x),tr.tolist())
    if not np.isnan(y[va]).all() or not np.isfinite(y[tr]).all():raise ValueError('Target decode boundary')
    worker=load(ROOT/'worker_template.py','_original_worker');np.save(HERE/'outer_X.npy',x[va]);np.save(HERE/'outer_parent.npy',parents['valid_pred'])
    tick=time.monotonic();last=tick;minfree=min(initial,before_import);maxrss=rss();cpu_start=me.cpu_times()
    def reserve():
        nonlocal minfree,maxrss,last
        v=free();minfree=min(minfree,v);maxrss=max(maxrss,rss())
        if v<5:raise RuntimeError('RESERVE_5GIB_EXCEEDED')
        if (ROOT/'STOP').exists() or (SOURCE/'STOP').exists() or (HERE/'STOP').exists():raise RuntimeError('Explicit session or owned STOP')
        if time.monotonic()-last>=45:
            last=time.monotonic();print(json.dumps(dict(phase='CROSS_TARGET_EXCHANGE_actual_internal',seconds=last-tick,min_ram_gib=minfree)),flush=True)
    def actual_shape(m,fitx,fity):
        reserve();z,cat=m.prep.transform(fitx);own=mod.Prep(fitx,names)
        if any(not np.array_equal(getattr(own,k),getattr(m.prep,k)) for k in ('center','scale','levels')):raise ValueError('Not ownfit prep')
        if not np.array_equal(m.scale,np.median(fity,0)):raise ValueError('Not ownfit target medians')
        with torch.random.fork_rng():
            torch.manual_seed(SEED);base=mod.Net(z.shape[1],cat.shape[1],m.c)
        n=min(32,len(z));tx=torch.from_numpy(z[:n]);tc=torch.from_numpy(cat[:n])
        with torch.no_grad():f=base.encode(tx,tc)
        initial_state_sha256=hashlib.sha256(b''.join(v.detach().numpy().tobytes() for v in base.state_dict().values())).hexdigest()
        motion={k:float(torch.linalg.vector_norm(v.detach()-dict(base.named_parameters())[k].detach())) for k,v in m.net.named_parameters()}
        probe=copy.deepcopy(m.net).double().eval();tx=tx.double();tc=tc.double();truth=torch.tensor(fity[:n],dtype=torch.float64);scale=torch.tensor(m.scale,dtype=torch.float64);normal=torch.tensor(fity.mean(0),dtype=torch.float64)
        risk=((scale*probe(tx,tc)-truth).abs()/normal).mean();p=probe.raw_exchange;grad=torch.autograd.grad(risk,p)[0]
        index=np.unravel_index(int(grad.abs().argmax()),tuple(grad.shape));value=float(p[index].detach());eps=1e-5
        with torch.no_grad():p[index]=value+eps
        plus=((scale*probe(tx,tc)-truth).abs()/normal).mean().detach()
        with torch.no_grad():p[index]=value-eps
        minus=((scale*probe(tx,tc)-truth).abs()/normal).mean().detach()
        with torch.no_grad():p[index]=value
        analytical=float(grad[index]);finite=float((plus-minus)/(2*eps));error=abs(analytical-finite)
        if error>1e-7+1e-4*max(abs(analytical),abs(finite)):raise ValueError('Exchange actual physical gradient mismatch')
        cross=[]
        for target,other in ((0,1),(1,0)):
            one=((scale*probe(tx,tc)-truth).abs()/normal)[:,target].mean()
            g=torch.autograd.grad(one,probe.first[other].weight)[0];cross.append(float(g.norm()))
        matrix=probe.matrices().detach();offdiag=torch.cat((matrix[:,:,0,1].flatten(),matrix[:,:,1,0].flatten()))
        if m.c['arm']=='private' and (bool((offdiag!=0).any()) or any(v!=0 for v in cross)):raise ValueError('Blocked cross-target boundary failed')
        return dict(fit_rows=len(fitx),ownfit_target_medians=m.scale.tolist(),ownfit_target_means=fity.mean(0).tolist(),initial_state_sha256=initial_state_sha256,initial_task_feature_RMS_first32_fitrows=f.square().mean((0,2)).sqrt().tolist(),parameter_L2_motion=motion,prep_center_sha256=hashlib.sha256(m.prep.center.tobytes()).hexdigest(),offdiagonal_exchange_L2=float(offdiag.norm()),cross_target_gradient_norms=cross,probe_rows=n,probe_precision='float64 actual selected or ownrefit state copy no fit; terminal selection weights not retained',physical_exchange_gradient_norm=float(grad.norm()),physical_exchange_fd_error=error)
    baseline=mod.physical_metrics(y[b],parents['selection_valid_pred'])
    result=dict(status='ACTUAL_PAIRED_INTERNAL_STARTED',seed=SEED,module_sha256=MODULE_HASH,helper_sha256=sha(HERE/'run.py'),source_gate_sha256=sha(gp),input_hashes={str(p):v for p,v in bindings.items()},budget=dict(fits=4,max_total_epochs=720),selection_W07_metrics=baseline,cold_epoch0_not_W07=True,initial_available_gib=initial,exact_preimport_gib=before_import,CPU_admission=admission,process_identity=identity,outer_targets_decoded=False,outer_scored=False,arms={});write('REPORT.json',result)
    total_epochs=0;fit_calls=0
    for arm in ('private','exchange'):
        reserve();start=time.monotonic();folder=HERE/arm;folder.mkdir(exist_ok=True);phases={}
        exclusive_marker(folder/'START.json',{**identity,'arm':arm})
        def instrument(*args,**kwargs):
            nonlocal fit_calls
            phase='selection' if kwargs.get('selection_y') is not None else 'refit';pt=time.monotonic();kwargs['callback']=reserve
            if args[0]!={**CONFIG,'arm':arm} or args[7]!=SEED:raise ValueError('Fixed scientific route drift')
            fit_calls=stage_budget(phases,phase,fit_calls)
            cpu=cpu_admission(arm+'_'+phase,psutil);exclusive_marker(folder/(phase+'_START.json'),{**identity,'arm':arm,'phase':phase,'fit_call':fit_calls})
            r=mod.fit_predict(*args,**kwargs);phases[phase]=dict(seconds=time.monotonic()-pt,fit_rows=len(args[1]),query_rows=len(args[4]),executed_epochs=r['curves'][-1]['epoch'],CPU_admission=cpu);return r
        selected,final=worker.learning_calls(types.SimpleNamespace(fit_predict=instrument),{**CONFIG,'arm':arm},x,y,parents,names,indices,SEED,callback=reserve)
        if not np.isnan(y[va]).all() or not np.isfinite(final['prediction']).all() or (final['prediction']<=0).any():raise ValueError('Final physical target boundary')
        total_epochs+=sum(v['executed_epochs'] for v in phases.values())
        if total_epochs>720 or len(final['curves'])!=selected['selected_settings']['epochs']+1:raise ValueError('Fixed budget/refit epoch')
        changed=parents['valid_pred'].copy();changed[:]=np.nan
        if not np.array_equal(final['model'].predict(x[va],changed),final['prediction']):raise ValueError('Cold graph parent numerical dependence')
        shape_selection=actual_shape(selected['model'],x[a],y[a]);shape_refit=actual_shape(final['model'],x[tr],y[tr])
        selected['model'].save(folder/'selection_model.pt');final['model'].save(folder/'model.pt')
        same=mod.Model.load(folder/'model.pt').predict(x[va],parents['valid_pred'])
        if not np.array_equal(same,final['prediction']):raise ValueError('Same-process cold mismatch')
        np.save(folder/'prediction.npy',final['prediction']);reserve()
        if free()<5.9:raise RuntimeError('DEFERRED_FRESH_CHILD_RAM')
        cpu_admission(arm+'_fresh_child',psutil)
        child=subprocess.run([sys.executable,'-X','utf8','-B',str(HERE/'run.py'),'--cold',arm],cwd=HERE,capture_output=True,text=True,encoding='utf-8')
        write(arm+'_COLD_PROCESS.json',dict(returncode=child.returncode,stdout=child.stdout,stderr=child.stderr))
        if child.returncode or not np.array_equal(np.load(folder/'fresh.npy',allow_pickle=False),final['prediction']):raise ValueError('Fresh cold mismatch '+child.stderr)
        epoch=selected['selected_settings']['epochs'];chosen=next(v for v in selected['curves'] if v['epoch']==epoch)
        if abs(chosen['selection_wmape_sum']-min(v['selection_wmape_sum'] for v in selected['curves']))>1e-10:raise ValueError('Selected joint metric not minimum')
        curves=dict(selection=selected['curves'],refit=final['curves'],selection_diagnostics=selected['diagnostics'],refit_diagnostics=final['diagnostics']);write(arm+'_CURVES.json',curves)
        record=dict(selected_settings=selected['selected_settings'],selected_metrics={k.removeprefix('selection_'):v for k,v in chosen.items() if k.startswith('selection_')},internal_gain_vs_W07_score=chosen['selection_score']-baseline['score'],shape_selection=shape_selection,shape_refit=shape_refit,phase_costs=phases,both_parent_targets_numerically_unused=True,same_cold_bitwise=True,fresh_cold_bitwise=True,terminal_selection_weights_retained=False,mechanism_activity_evidence_scope='selected and fixed-ownrefit states only; full terminal loss curve does not prove terminal exchange activation',selection_model_sha256=sha(folder/'selection_model.pt'),model_sha256=sha(folder/'model.pt'),prediction_sha256=sha(folder/'prediction.npy'),curves_sha256=sha(HERE/(arm+'_CURVES.json')),seconds=time.monotonic()-start)
        result['arms'][arm]=record;reserve();result.update(min_sampled_available_gib=minfree,max_sampled_rss_gib=maxrss,peak_own_rss_gib=peak(),seconds=time.monotonic()-tick,total_executed_epochs=total_epochs);write('REPORT.json',result)
        print(json.dumps(dict(arm=arm,selected_epoch=epoch,internal_gain_vs_W07_score=record['internal_gain_vs_W07_score'],seconds=record['seconds'])),flush=True)
    for name,h in gate['source_files'].items():
        if sha(SOURCE/name)!=h:raise ValueError('Postrun gated source drift '+name)
    for p,h in bindings.items():
        if sha(p)!=h:raise ValueError('Postrun input drift '+str(p))
    if fit_calls!=4:raise ValueError('Exact paired fit count')
    endcpu=me.cpu_times();result.update(status='ACTUAL_DEV0_PAIRED_ENGINEERING_PASS_PENDING_ROOT_REVIEW',actual_fit_calls=fit_calls,own_cpu_seconds=endcpu.user+endcpu.system-cpu_start.user-cpu_start.system);write('REPORT.json',result)
    compact={k:v for k,v in result.items() if k not in ('input_hashes','arms')};compact['report_sha256']=sha(HERE/'REPORT.json')
    compact['arms']={arm:{k:v for k,v in r.items() if k not in ('shape_selection','shape_refit')} for arm,r in result['arms'].items()};write('COMPACT.json',compact)
if __name__=='__main__':
    try:main()
    except Exception as error:
        write('ERROR_'+str(os.getpid())+'_'+str(time.time_ns())+'.json',dict(status='ENGINEERING_FAIL_CLOSED_NOT_SCIENTIFIC_NEGATIVE',error=str(error),traceback=traceback.format_exc(),outer_scored=False));raise
