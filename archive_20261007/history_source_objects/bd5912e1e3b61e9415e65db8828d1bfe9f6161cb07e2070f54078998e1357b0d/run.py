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
def main():
    initial=free()
    if initial<5.9:raise RuntimeError('DEFERRED_PREIMPORT_RAM '+str(initial))
    expected={'sliced_covariance.py':'679c5fa2a11e6b3edc5848d7880320d5bec361a08afe031e2b70f81693bfbd61'}
    gate=json.loads((ROOT/'reviews/SLICE_COVARIANCE_SOURCE_ROOT_REVIEW.json').read_text('utf-8'))
    if gate['status']!='ROOT_SOURCE_APPROVED_FOR_ONE_PAIRED_INTERNAL_ENGINEERING':raise ValueError('source gate')
    for name,h in gate['source_files'].items():
        if sha(SOURCE/name)!=h:raise ValueError('source gate drift '+name)
    for name,h in expected.items():
        if sha(SOURCE/name)!=h:raise ValueError('source drift '+name)
    import numpy as np, torch, psutil
    torch.set_num_threads(1)
    model=load(SOURCE/'sliced_covariance.py','_slice_covariance')
    if len(sys.argv)>1:
        _,_,arm=sys.argv
        pred=model.Model.load(HERE/arm/'model.pt').predict(np.load(HERE/'outer_X.npy'),np.load(HERE/'outer_parent.npy'))
        np.save(HERE/arm/'fresh.npy',pred)
        write(arm+'_FRESH_RESOURCE.json',dict(initial_available_gib=initial,final_available_gib=free(),rss_gib=psutil.Process().memory_info().rss/2**30))
        return
    bindings={ROOT/'worker_template.py':'b59f109a5a4bbf8d947f1f24ed8f9ced4b77912bb5bf897802e7783ef14faa51',ROOT/'data/dataset.npz':'bb67ba7d846f9f0cd8fb3930b02cdab968a2c7f022ff322d5d8fb2a1d9d28841',ROOT/'data/protocol.json':'f95e0375746ebe7ab5c9f0f6e8837eafcadb4bad50f272b4ee31bba1a7227abd',ROOT/'data/parents_w07/dev0/predictions.npz':'359dd541c0391db5c7c445bae4ca0ef0248e9d73e55cce2ea6db5324c7ad891e',ROOT/'data/parents_w07/dev0/metadata.json':'afb9961381bf4cd242349a34146af036590396fc15835583a988b36a54a47434',ROOT/'service_objective/teacher_adapter.py':'2b83341b84f5badb28b2e5523872ba4acc7c3df6173e8c1bc89ff5b0a1e2ee42'}
    for p,h in bindings.items():
        if sha(p)!=h:raise ValueError('input drift '+str(p))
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
    cpu_start=psutil.Process().cpu_times()
    last=time.monotonic()
    def reserve():
        nonlocal minfree,maxrss,last
        v=free();minfree=min(minfree,v);maxrss=max(maxrss,psutil.Process().memory_info().rss/2**30)
        if v<5:raise RuntimeError('RESERVE_5GIB_EXCEEDED')
        if time.monotonic()-last>=45:
            last=time.monotonic();print(json.dumps(dict(phase='P6_engineering_alive',seconds=last-tick,min_ram_gib=minfree,max_rss_gib=maxrss)),flush=True)
    result=dict(status='ACTUAL_DEV0_STARTED',seed=2026100301,initial_available_gib=initial,source_hashes=expected,input_hashes={str(p):h for p,h in bindings.items()},outer_targets_decoded=False,outer_scored=False,arms={})
    write('REPORT.json',result)
    result['synthetic_rerun']=False
    result['synthetic_basis']='Root bound current 11 contracts passed; source unchanged'
    for arm in ('pca','slice_covariance'):
        reserve();at=time.monotonic();folder=HERE/arm;folder.mkdir(exist_ok=True)
        selected,final=worker.learning_calls(model,dict(arm=arm,projection_dim=8,slices=8,cov_ridge=.01,width=64,max_epochs=180,patience=25,batch_size=128,lr=.001,weight_decay=.001),x,y,parents,names,indices,2026100301,callback=reserve)
        if not np.isfinite(final['prediction']).all() or (final['prediction']<=0).any() or not np.isnan(y[va]).all() or not np.array_equal(final['prediction'][:,0],parents['valid_pred'][:,0]):raise ValueError('target scope or Iron')
        final['model'].save(folder/'model.pt');same=model.Model.load(folder/'model.pt').predict(x[va],parents['valid_pred'])
        if not np.array_equal(same,final['prediction']):raise ValueError('same cold mismatch')
        np.save(folder/'prediction.npy',final['prediction']);reserve()
        if free()<5.9:raise RuntimeError('DEFERRED_FRESH_CHILD_RAM')
        cp=subprocess.run([sys.executable,'-X','utf8','-B',str(HERE/'run.py'),'--cold',arm],cwd=HERE,capture_output=True,text=True,encoding='utf-8')
        write(arm+'_COLD_PROCESS.json',dict(returncode=cp.returncode,stdout=cp.stdout,stderr=cp.stderr))
        if cp.returncode or not np.array_equal(np.load(folder/'fresh.npy'),final['prediction']):raise ValueError('fresh cold failure '+cp.stderr)
        curves=selected['curves'];epoch=selected['selected_settings']['epochs'];base=curves[0]['selection_time_mae_min'];chosen=next(r['selection_time_mae_min'] for r in curves if r['epoch']==epoch)
        record=dict(representation=dict(selection_diagnostics=selected['diagnostics'],refit_diagnostics=final['diagnostics'],selection_axes_sha256=hashlib.sha256(selected['model'].prep.axes.tobytes()).hexdigest(),refit_axes_sha256=hashlib.sha256(final['model'].prep.axes.tobytes()).hexdigest(),selection_refit_projector_frobenius=float(np.linalg.norm(selected['model'].prep.axes@selected['model'].prep.axes.T-final['model'].prep.axes@final['model'].prep.axes.T)),selection_refit_whitening_frobenius=float(np.linalg.norm(selected['model'].prep.whitening-final['model'].prep.whitening)),selection_refit_principal_cosines=np.linalg.svd(selected['model'].prep.axes.T@final['model'].prep.axes,compute_uv=False).tolist(),fit_partition_rows=[len(a),len(tr)]),selected_settings=selected['selected_settings'],selection_curves=curves,refit_curves=final['curves'],selection_W07_time_mae_min=base,selected_time_mae_min=chosen,internal_gain_min=base-chosen,outer_Iron_bitwise_unchanged=True,same_process_cold_bitwise=True,fresh_process_cold_bitwise=True,model_sha256=sha(folder/'model.pt'),prediction_sha256=sha(folder/'prediction.npy'),seconds=time.monotonic()-at)
        result['arms'][arm]=record;reserve();result.update(min_available_gib=minfree,max_own_rss_gib=maxrss,seconds=time.monotonic()-tick);write('REPORT.json',result)
        print(json.dumps(dict(arm=arm,epoch=epoch,internal_gain_min=base-chosen,seconds=record['seconds'])),flush=True)
    for name,h in expected.items():
        if sha(SOURCE/name)!=h:raise ValueError('postrun source drift')
    result['status']='ACTUAL_DEV0_PAIRED_ENGINEERING_PASS_PENDING_ROOT_REVIEW';cpu_end=psutil.Process().cpu_times();result['own_cpu_seconds']=(cpu_end.user+cpu_end.system)-(cpu_start.user+cpu_start.system);write('REPORT.json',result)
if __name__=='__main__':
    try:main()
    except Exception as e:
        write('ERROR.json',dict(status='ENGINEERING_FAIL_CLOSED',error=str(e),traceback=traceback.format_exc(),outer_scored=False));raise
