import os,sys
sys.dont_write_bytecode=True
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import ctypes,hashlib,importlib.util,json,pathlib,subprocess,time,traceback,shutil
HERE=pathlib.Path(__file__).resolve().parent
SOURCE=HERE.parent;ROOT=SOURCE.parents[1]
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def write(name,v):(HERE/name).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def free():
    class S(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong),('total',ctypes.c_ulonglong),('available',ctypes.c_ulonglong),('page',ctypes.c_ulonglong),('available_page',ctypes.c_ulonglong),('virtual',ctypes.c_ulonglong),('available_virtual',ctypes.c_ulonglong),('extended',ctypes.c_ulonglong)]
    s=S();s.length=ctypes.sizeof(s)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)):raise OSError('memory status')
    return s.available/2**30
def load(p,name):
    s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def jsonable(v):
    if isinstance(v,dict):return {k:jsonable(a) for k,a in v.items()}
    if isinstance(v,(list,tuple)):return [jsonable(a) for a in v]
    if hasattr(v,'tolist'):return v.tolist()
    return v

def save_fit_state(m,folder,stage):
    import numpy as np
    np.save(folder/(stage+'_support_X.npy'),m.memory);np.save(folder/(stage+'_support_Time_normalized.npy'),m.labels)
    state=dict(prep=jsonable(m.prep.__dict__),target_center_min=m.center,target_scale_min=m.scale,support_rows=len(m.memory),support_X_sha256=sha(folder/(stage+'_support_X.npy')),support_Time_sha256=sha(folder/(stage+'_support_Time_normalized.npy')))
    (folder/(stage+'_fit_state.json')).write_text(json.dumps(state,indent=2,allow_nan=False),'utf-8');return state

def cdf_diagnostics(m,x,reserve,mod,exclude=None):
    import numpy as np,torch
    z=m.transform(x);m.net.eval();cdf=[];served=[];density=[];difference=[];ent=[]
    with torch.no_grad():
        for start in range(0,len(x),128):
            reserve();q=torch.from_numpy(z[start:start+128]);ex=None if exclude is None else torch.tensor(exclude[start:start+128],dtype=torch.long);pred,w=m.net(q,torch.from_numpy(m.memory),torch.from_numpy(m.labels),ex);loc=torch.from_numpy(m.labels)[None,:].expand(len(q),-1);scale=torch.full_like(loc,m.c['component_scale']);med=mod.median(loc,scale,w);f=torch.sigmoid((med[:,None]-loc)/scale);den=(w*f*(1-f)/scale).sum(1)
            cdf.extend(((w*f).sum(1)-.5).abs().tolist());served.extend(((w*torch.sigmoid((pred[:,None]-loc)/scale)).sum(1)-.5).abs().tolist());density.extend(den.tolist());difference.extend(((med-(w*loc).sum(1)).abs()*m.scale).tolist());ent.extend((-(w*w.clamp_min(1e-12).log()).sum(1)).tolist());reserve()
    if not np.isfinite(density).all() or max(cdf,default=0)>1e-5:raise ValueError('CDF numerical residual or nonfinite density')
    return dict(query_rows=len(x),max_median_CDF_residual=float(max(cdf,default=0)),max_served_CDF_residual=float(max(served,default=0)),minimum_median_density=float(min(density,default=0)),density_floor=1e-7,density_floor_fraction=float(np.mean(np.asarray(density)<1e-7)),mean_median_minus_weighted_mean_min=float(np.mean(difference)),mean_neighbor_entropy=float(np.mean(ent)))

def main():
    initial=free()
    if initial<5.9:raise RuntimeError('DEFERRED_PREIMPORT_RAM '+str(initial))
    gate=ROOT/'reviews/MEDIAN_MEMORY_SOURCE_ROOT_REVIEW.json'
    if not gate.exists():raise RuntimeError('ROOT_SOURCE_GATE_PENDING')
    gate_state=json.loads(gate.read_text('utf-8'))
    if gate_state.get('status')!='ROOT_SOURCE_APPROVED_FOR_ONE_PAIRED_INTERNAL_ENGINEERING':raise RuntimeError('ROOT_GATE_NOT_APPROVED')
    for name,digest in gate_state['source_files'].items():
        if sha(SOURCE/name)!=digest:raise ValueError('Root gated source drift '+name)
    if sha(HERE/'run.py')!=gate_state['actual_engineering_helper_sha256']:raise ValueError('Root gated helper drift')
    write('ROOT_GATE_SNAPSHOT.json',gate_state)
    expected={'median_memory.py':'07be99cee9aaf7306c01ad3688b5c877f1b6258bb5f12354d2731957b9925d4e'}
    for name,h in expected.items():
        if sha(SOURCE/name)!=h:raise ValueError('source drift '+name)
    bindings={ROOT/'worker_template.py':'b59f109a5a4bbf8d947f1f24ed8f9ced4b77912bb5bf897802e7783ef14faa51',ROOT/'data/dataset.npz':'bb67ba7d846f9f0cd8fb3930b02cdab968a2c7f022ff322d5d8fb2a1d9d28841',ROOT/'data/protocol.json':'f95e0375746ebe7ab5c9f0f6e8837eafcadb4bad50f272b4ee31bba1a7227abd',ROOT/'data/parents_w07/dev0/predictions.npz':'359dd541c0391db5c7c445bae4ca0ef0248e9d73e55cce2ea6db5324c7ad891e',ROOT/'data/parents_w07/dev0/metadata.json':'afb9961381bf4cd242349a34146af036590396fc15835583a988b36a54a47434',ROOT/'service_objective/teacher_adapter.py':'2b83341b84f5badb28b2e5523872ba4acc7c3df6173e8c1bc89ff5b0a1e2ee42'}
    for p,h in bindings.items():
        if sha(p)!=h:raise ValueError('input drift '+str(p))
    preimport_actual=free()
    if preimport_actual<5.9:raise RuntimeError('DEFERRED_EXACT_PREIMPORT_RAM '+str(preimport_actual))
    import numpy as np, torch, psutil
    torch.set_num_threads(1)
    model=load(SOURCE/'median_memory.py','_median_memory')
    if len(sys.argv)>1:
        _,_,arm=sys.argv
        pred=model.Model.load(HERE/arm/'model.pt').predict(np.load(HERE/'outer_X.npy'),np.load(HERE/'outer_parent.npy'))
        np.save(HERE/arm/'fresh.npy',pred)
        write(arm+'_FRESH_RESOURCE.json',dict(initial_available_gib=initial,final_available_gib=free(),rss_gib=psutil.Process().memory_info().rss/2**30))
        return
    meta=json.loads((ROOT/'data/parents_w07/dev0/metadata.json').read_text('utf-8'))
    if meta['parent_recipe_hash']!='345de1c6df289a45cb5db7737a37c28a8c114b97ffa41a7534e4db3f074872e2' or meta.get('full_training_weights_used') is not False:raise ValueError('illegal parent')
    with np.load(ROOT/'data/dataset.npz',allow_pickle=False) as z:x=z['X'].astype(float);names=z['names'].tolist()
    protocol=json.loads((ROOT/'data/protocol.json').read_text('utf-8'))
    if names!=protocol['feature_names'] or len(x)!=protocol['rows']:raise ValueError('schema')
    with np.load(ROOT/'data/parents_w07/dev0/predictions.npz',allow_pickle=False) as z:
        indices={k:z[k].astype(int) for k in ('selection_train_idx','selection_valid_idx','train_idx','valid_idx')}
        parents={k:z[k].copy() for k in ('selection_train_oof','selection_valid_pred','train_oof','valid_pred')}
    a,b,tr,va=[indices[k] for k in ('selection_train_idx','selection_valid_idx','train_idx','valid_idx')]
    if any(len(np.unique(v))!=len(v) or (v<0).any() or (v>=len(x)).any() for v in indices.values()) or np.intersect1d(tr,va).size or np.intersect1d(a,b).size or not np.array_equal(np.sort(np.r_[a,b]),np.sort(tr)):raise ValueError('partition')
    adapter=load(ROOT/'service_objective/teacher_adapter.py','_target_decoder');y=adapter.selective_targets(ROOT/'data/dataset.npz',len(x),tr.tolist())
    if not np.isnan(y[va]).all():raise ValueError('outer labels decoded')
    worker=load(ROOT/'worker_template.py','_worker');np.save(HERE/'outer_X.npy',x[va]);np.save(HERE/'outer_parent.npy',parents['valid_pred'])
    tick=time.monotonic();minfree=initial;maxrss=0.
    last=time.monotonic()
    def reserve():
        nonlocal minfree,maxrss,last
        v=free();minfree=min(minfree,v);maxrss=max(maxrss,psutil.Process().memory_info().rss/2**30)
        if v<5:raise RuntimeError('RESERVE_5GIB_EXCEEDED')
        if time.monotonic()-last>=45:
            last=time.monotonic();print(json.dumps(dict(phase='MEDIAN_MEMORY_engineering_alive',seconds=last-tick,min_ram_gib=minfree)),flush=True)
    result=dict(local_only=True,all_development_reused=True,budget=dict(engineering_fits=4,engineering_maximum_epochs=320,formal_fits=8,formal_maximum_epochs=640),helper_sha256=sha(HERE/'run.py'),status='ACTUAL_DEV0_STARTED',seed=2026100301,initial_available_gib=initial,exact_preimport_available_gib=preimport_actual,source_hashes=expected,input_hashes={str(p):h for p,h in bindings.items()},outer_targets_decoded=False,outer_scored=False,arms={})
    write('REPORT.json',result)
    parent_inner=float(np.abs(parents['selection_valid_pred'][:,1]-y[b,1]).mean())
    result['selection_W07_time_mae_min']=parent_inner
    for arm in ('mean','median'):
        reserve();at=time.monotonic();folder=HERE/arm;folder.mkdir(exist_ok=True)
        phase_reports={}
        def instrument(*args,**kwargs):
            phase='selection' if kwargs.get('selection_y') is not None else 'refit';ptick=time.monotonic();before=free();phase_min=before;phase_rss=0.
            def phase_guard():
                nonlocal phase_min,phase_rss
                reserve();phase_min=min(phase_min,free());phase_rss=max(phase_rss,psutil.Process().memory_info().rss/2**30)
            kwargs['callback']=phase_guard
            out=model.fit_predict(*args,**kwargs);phase_guard();phase_reports[phase]=dict(seconds=time.monotonic()-ptick,initial_available_gib=before,final_available_gib=free(),minimum_available_gib=phase_min,max_own_rss_gib=phase_rss,fit_rows=len(args[1]),query_rows=len(args[4]),epochs=out['curves'][-1]['epoch'],optimizer_steps=out['curves'][-1]['epoch']*((len(args[1])+127)//128))
            return out
        import types
        selected,final=worker.learning_calls(types.SimpleNamespace(fit_predict=instrument),dict(arm=arm),x,y,parents,names,indices,2026100301,callback=reserve)
        if not np.isnan(y[va]).all() or not np.array_equal(final['prediction'][:,0],parents['valid_pred'][:,0]):raise ValueError('target scope or Iron')
        if not np.isfinite(final['prediction']).all():raise ValueError('Nonfinite prediction')
        selected['model'].save(folder/'selection_model.pt')
        selected_meta=save_fit_state(selected['model'],folder,'selection')
        refit_meta=save_fit_state(final['model'],folder,'refit')
        selected_cdf=cdf_diagnostics(selected['model'],x[b],reserve,model)
        selected_fit_cdf=cdf_diagnostics(selected['model'],x[a],reserve,model,np.arange(len(a)))
        refit_cdf=cdf_diagnostics(final['model'],x[va],reserve,model)
        refit_fit_cdf=cdf_diagnostics(final['model'],x[tr],reserve,model,np.arange(len(tr)))
        final['model'].save(folder/'model.pt');same=model.Model.load(folder/'model.pt').predict(x[va],parents['valid_pred'])
        if not np.array_equal(same,final['prediction']):raise ValueError('same cold mismatch')
        np.save(folder/'prediction.npy',final['prediction']);reserve()
        if free()<5.9:raise RuntimeError('DEFERRED_FRESH_CHILD_RAM')
        cp=subprocess.run([sys.executable,'-X','utf8','-B',str(HERE/'run.py'),'--cold',arm],cwd=HERE,capture_output=True,text=True,encoding='utf-8')
        write(arm+'_COLD_PROCESS.json',dict(returncode=cp.returncode,stdout=cp.stdout,stderr=cp.stderr))
        if cp.returncode or not np.array_equal(np.load(folder/'fresh.npy'),final['prediction']):raise ValueError('fresh cold failure '+cp.stderr)
        curves=selected['curves'];epoch=selected['selected_settings']['epochs'];base=float(np.abs(parents['selection_valid_pred'][:,1]-y[b,1]).mean());cold=curves[0]['selection_time_mae_min'];chosen=next(r['selection_time_mae_min'] for r in curves if r['epoch']==epoch)
        record=dict(selection_fit_CDF=selected_fit_cdf,refit_fit_CDF=refit_fit_cdf,selection_fit_state=selected_meta,refit_fit_state=refit_meta,selection_cdf=selected_cdf,refit_cdf=refit_cdf,phase_reports=phase_reports,selection_cold_initial_time_mae_min=cold,selection_diagnostics=selected['diagnostics'],refit_diagnostics=final['diagnostics'],selected_settings=selected['selected_settings'],selection_curves=curves,refit_curves=final['curves'],selection_W07_time_mae_min=base,selected_time_mae_min=chosen,internal_gain_min=base-chosen,outer_Iron_bitwise_unchanged=True,same_process_cold_bitwise=True,fresh_process_cold_bitwise=True,model_sha256=sha(folder/'model.pt'),prediction_sha256=sha(folder/'prediction.npy'),seconds=time.monotonic()-at)
        result['arms'][arm]=record;reserve();result.update(min_available_gib=minfree,max_own_rss_gib=maxrss,seconds=time.monotonic()-tick);write('REPORT.json',result)
        print(json.dumps(dict(arm=arm,epoch=epoch,internal_gain_min=base-chosen,seconds=record['seconds'])),flush=True)
    for name,h in expected.items():
        if sha(SOURCE/name)!=h:raise ValueError('postrun source drift')
    result['status']='ACTUAL_DEV0_PAIRED_ENGINEERING_PASS_PENDING_ROOT_REVIEW';write('REPORT.json',result)
if __name__=='__main__':
    try:main()
    except Exception as e:
        write('ERROR.json',dict(status='ENGINEERING_FAIL_CLOSED',error=str(e),traceback=traceback.format_exc(),outer_scored=False));raise
