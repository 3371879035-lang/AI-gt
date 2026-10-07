"""Owned paired actual internal gate. No action until explicit root hash gate.

Cold child contains only outer-X and parent predictions, never outer targets.
Engineering4fits<=1024epochs; formal8fits<=2048epochs are separate scopes.
"""
import os,sys
sys.dont_write_bytecode=True
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import copy,ctypes,hashlib,importlib.util,json,pathlib,subprocess,time,traceback
HERE=pathlib.Path(__file__).resolve().parent;SOURCE=HERE.parent;ROOT=SOURCE.parents[1]
MODULE_HASH='32fa7d2b5acbd716c62b2ac18f69dd32de4a486f3b283ad8eb28edb315392462'
SEED=2026100301
CONFIG=dict(width=256,latent=64,n_bins=4,steps=16,contraction=.8,max_epochs=256,patience=40,batch_size=128,lr=.001,weight_decay=.001)
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def write(name,value):(HERE/name).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def free():
    class S(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ('total','available','page','available_page','virtual','available_virtual','extended')]
    s=S();s.length=ctypes.sizeof(s)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)):raise OSError('RAM query')
    return s.available/2**30
def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
def main():
    initial=free()
    if initial<5.9:raise RuntimeError('DEFERRED_PREIMPORT_RAM '+str(initial))
    gate=json.loads((ROOT/'reviews/CONTRACTIVE_DEPTH_SOURCE_ROOT_REVIEW.json').read_text('utf-8'))
    if gate['status']!='ROOT_SOURCE_APPROVED_FOR_ONE_PAIRED_INTERNAL_ENGINEERING':raise ValueError('Root source gate')
    if gate['engineering_helper_sha256']!=sha(HERE/'run.py'):raise ValueError('Root helper hash gate')
    if gate['engineering_budget_amendment_sha256']!=sha(HERE/'BUDGET_AMENDMENT.json'):raise ValueError('Budget amendment gate')
    for name,digest in gate['source_files'].items():
        if sha(SOURCE/name)!=digest:raise ValueError('Root source gate drift '+name)
    if sha(SOURCE/'contractive_depth.py')!=MODULE_HASH:raise ValueError('Module drift')
    amendment=json.loads((HERE/'BUDGET_AMENDMENT.json').read_text('utf-8'))
    if amendment['engineering']['total_fits']!=4 or amendment['engineering']['total_epoch_upper_bound']!=1024:raise ValueError('Engineering budget drift')
    import numpy as np,torch,psutil
    torch.set_num_threads(1);model=load(SOURCE/'contractive_depth.py','_cold_contractive_depth')
    process=psutil.Process()
    def rss():return process.memory_info().rss/2**30
    def peak_rss():return getattr(process.memory_info(),'peak_wset',process.memory_info().rss)/2**30
    if len(sys.argv)>1:
        if len(sys.argv)!=3 or sys.argv[1]!='--cold' or sys.argv[2] not in ('one_pass','tied_depth'):raise ValueError('Cold arguments')
        arm=sys.argv[2]
        pred=model.Model.load(HERE/arm/'model.pt').predict(np.load(HERE/'outer_X.npy',allow_pickle=False),np.load(HERE/'outer_parent.npy',allow_pickle=False))
        np.save(HERE/arm/'fresh.npy',pred)
        write(arm+'_FRESH_RESOURCE.json',dict(initial_available_gib=initial,final_available_gib=free(),rss_gib=rss(),peak_rss_gib=peak_rss(),labels_present=False))
        return
    bindings={ROOT/'worker_template.py':'b59f109a5a4bbf8d947f1f24ed8f9ced4b77912bb5bf897802e7783ef14faa51',ROOT/'data/dataset.npz':'bb67ba7d846f9f0cd8fb3930b02cdab968a2c7f022ff322d5d8fb2a1d9d28841',ROOT/'data/protocol.json':'f95e0375746ebe7ab5c9f0f6e8837eafcadb4bad50f272b4ee31bba1a7227abd',ROOT/'data/parents_w07/dev0/predictions.npz':'359dd541c0391db5c7c445bae4ca0ef0248e9d73e55cce2ea6db5324c7ad891e',ROOT/'data/parents_w07/dev0/metadata.json':'afb9961381bf4cd242349a34146af036590396fc15835583a988b36a54a47434',ROOT/'service_objective/teacher_adapter.py':'2b83341b84f5badb28b2e5523872ba4acc7c3df6173e8c1bc89ff5b0a1e2ee42'}
    for path,digest in bindings.items():
        if sha(path)!=digest:raise ValueError('Input drift '+str(path))
    meta=json.loads((ROOT/'data/parents_w07/dev0/metadata.json').read_text('utf-8'))
    if meta['parent_recipe_hash']!='345de1c6df289a45cb5db7737a37c28a8c114b97ffa41a7534e4db3f074872e2' or meta.get('full_training_weights_used') is not False:raise ValueError('Illegal parent')
    with np.load(ROOT/'data/dataset.npz',allow_pickle=False) as packet:x=packet['X'].astype(float);names=packet['names'].tolist()
    protocol=json.loads((ROOT/'data/protocol.json').read_text('utf-8'))
    if names!=protocol['feature_names'] or len(x)!=protocol['rows']:raise ValueError('Schema')
    with np.load(ROOT/'data/parents_w07/dev0/predictions.npz',allow_pickle=False) as packet:
        indices={k:packet[k].astype(int) for k in ('selection_train_idx','selection_valid_idx','train_idx','valid_idx')}
        parents={k:packet[k].copy() for k in ('selection_train_oof','selection_valid_pred','train_oof','valid_pred')}
    a,b,tr,va=[indices[k] for k in ('selection_train_idx','selection_valid_idx','train_idx','valid_idx')]
    if any(len(np.unique(v))!=len(v) or (v<0).any() or (v>=len(x)).any() for v in indices.values()) or np.intersect1d(tr,va).size or np.intersect1d(a,b).size or not np.array_equal(np.sort(np.r_[a,b]),np.sort(tr)):raise ValueError('Partitions')
    decoder=load(ROOT/'service_objective/teacher_adapter.py','_selective_decoder')
    y=decoder.selective_targets(ROOT/'data/dataset.npz',len(x),tr.tolist())
    if not np.isnan(y[va]).all() or not np.isfinite(y[tr]).all():raise ValueError('Selective target scope')
    worker=load(ROOT/'worker_template.py','_original_worker')
    np.save(HERE/'outer_X.npy',x[va]);np.save(HERE/'outer_parent.npy',parents['valid_pred'])
    tick=time.monotonic();minfree=initial;maxrss=rss();last=tick;cpu_start=process.cpu_times()
    def reserve():
        nonlocal minfree,maxrss,last
        value=free();minfree=min(minfree,value);maxrss=max(maxrss,rss())
        if value<5:raise RuntimeError('RESERVE_5GIB_EXCEEDED')
        if (ROOT/'STOP').exists():raise RuntimeError('Explicit session STOP')
        if time.monotonic()-last>=45:
            last=time.monotonic();print(json.dumps(dict(phase='P8_actual_internal',seconds=last-tick,min_ram_gib=minfree,max_rss_gib=maxrss)),flush=True)
    w07_inner=float(np.abs(parents['selection_valid_pred'][:,1]-y[b,1]).mean())
    result=dict(status='ACTUAL_PAIRED_INTERNAL_STARTED',seed=SEED,module_sha256=MODULE_HASH,helper_sha256=sha(HERE/'run.py'),budget_amendment_sha256=sha(HERE/'BUDGET_AMENDMENT.json'),input_hashes={str(p):h for p,h in bindings.items()},outer_targets_decoded=False,outer_scored=False,selection_W07_time_mae_min=w07_inner,cold_epoch0_is_not_W07=True,arms={})
    write('REPORT.json',result)
    for arm in ('one_pass','tied_depth'):
        reserve();at=time.monotonic();folder=HERE/arm;folder.mkdir(exist_ok=True)
        selected,final=worker.learning_calls(model,{**CONFIG,'arm':arm},x,y,parents,names,indices,SEED,callback=reserve)
        if not np.isnan(y[va]).all() or not np.isfinite(final['prediction']).all() or (final['prediction']<=0).any() or not np.array_equal(final['prediction'][:,0],parents['valid_pred'][:,0]):raise ValueError('Prediction scope/Iron')
        if len(selected['curves'])>257 or len(final['curves'])>257:raise ValueError('Budget exceeded')
        epoch=selected['selected_settings']['epochs'];chosen=next(row['selection_time_mae_min'] for row in selected['curves'] if row['epoch']==epoch)
        final['model'].save(folder/'model.pt');same=model.Model.load(folder/'model.pt').predict(x[va],parents['valid_pred'])
        if not np.array_equal(same,final['prediction']):raise ValueError('Same-process cold mismatch')
        altered=parents['valid_pred'].copy();altered[:,1]+=1.0
        if not np.array_equal(final['model'].predict(x[va],altered),final['prediction']):raise ValueError('Actual parent-Time dependence')
        np.save(folder/'prediction.npy',final['prediction']);reserve()
        if free()<5.9:raise RuntimeError('DEFERRED_FRESH_CHILD_RAM')
        child=subprocess.run([sys.executable,'-X','utf8','-B',str(HERE/'run.py'),'--cold',arm],cwd=HERE,capture_output=True,text=True,encoding='utf-8')
        write(arm+'_COLD_PROCESS.json',dict(returncode=child.returncode,stdout=child.stdout,stderr=child.stderr))
        if child.returncode or not np.array_equal(np.load(folder/'fresh.npy',allow_pickle=False),final['prediction']):raise ValueError('Fresh-process cold mismatch '+child.stderr)
        reserve();probe=copy.deepcopy(final['model'].net).double().eval();tx=torch.from_numpy(final['model'].prep.transform(x[tr[:64]])).double()
        truth=torch.tensor(y[tr[:64],1],dtype=torch.float64);weight=final['model'].net.recurrent_weight().detach().double()
        singular=torch.linalg.svdvals(weight);rho=float(singular.max())
        if rho>.80002:raise ValueError('Actual float32 contraction outside declared tolerance')
        derivative=[]
        for label,parameter,index in [('skew_raw',probe.skew_raw,(0,1)),('encoder_first',probe.encoder[0].weight,(0,0)),('readout_last',probe.readout[-1].weight,(0,0))]:
            reserve();loss=(final['model'].scale*probe(tx)-truth).abs().mean();grad=torch.autograd.grad(loss,parameter)[0]
            original=float(parameter[index].detach());epsilon=1e-5
            baseline_sign=torch.sign(final['model'].scale*probe(tx)-truth).detach();no_kink=False
            # Numerical derivative backoff only: no fitting or recipe changes.
            for _ in range(4):
                with torch.no_grad():parameter[index]=original+epsilon
                plus_residual=(final['model'].scale*probe(tx)-truth).detach()
                with torch.no_grad():parameter[index]=original-epsilon
                minus_residual=(final['model'].scale*probe(tx)-truth).detach()
                with torch.no_grad():parameter[index]=original
                if torch.equal(torch.sign(plus_residual),baseline_sign) and torch.equal(torch.sign(minus_residual),baseline_sign):no_kink=True;break
                epsilon*=.1
            if not no_kink:raise ValueError('Physical MAE kink prevents numerical derivative certificate '+label)
            plus=plus_residual.abs().mean();minus=minus_residual.abs().mean()
            analytic=float(grad[index].detach());finite=float((plus-minus)/(2*epsilon));error=abs(analytic-finite)
            if error>1e-5+1e-4*max(abs(analytic),abs(finite)):raise ValueError('Actual fit-label physical gradient mismatch '+label)
            derivative.append(dict(parameter=label,index=list(index),analytic=analytic,finite_difference=finite,absolute_error=error,gradient_norm=float(torch.linalg.vector_norm(grad).detach()),finite_difference_epsilon=epsilon,no_absolute_loss_kink_crossed=True))
        phase={}
        for steps in (1,16):
            reserve();start=time.perf_counter()
            with torch.no_grad():_,trace=probe.latent_state(tx,steps=steps,diagnostics=True)
            phase[str(steps)]=dict(seconds=time.perf_counter()-start,trace=trace)
        reserve();start=time.perf_counter();probe.zero_grad();loss=(final['model'].scale*probe(tx)-truth).abs().mean();loss.backward();backward_seconds=time.perf_counter()-start
        curves=dict(selection=selected['curves'],refit=final['curves'],selection_diagnostics=selected['diagnostics'],refit_diagnostics=final['diagnostics']);write(arm+'_CURVES.json',curves)
        record=dict(selected_settings=selected['selected_settings'],cold_epoch0_time_mae_min=selected['curves'][0]['selection_time_mae_min'],selected_time_mae_min=chosen,internal_gain_vs_cold_epoch0_min=selected['curves'][0]['selection_time_mae_min']-chosen,internal_gain_vs_W07_min=w07_inner-chosen,own_fit_rebuild=dict(selection_rows=selected['diagnostics']['fit_rows'],refit_rows=final['diagnostics']['fit_rows'],selection_prep_center_sha256=hashlib.sha256(selected['model'].prep.center.tobytes()).hexdigest(),refit_prep_center_sha256=hashlib.sha256(final['model'].prep.center.tobytes()).hexdigest(),selection_target_median_scale=selected['model'].scale,refit_target_median_scale=final['model'].scale),actual_float32_max_recurrent_singular_value=rho,physical_mae_gradient_probe=dict(precision='Float64 model copy at actual final weights,64 official fit-X and fit labels; not an additional fit.',rows=min(64,len(tr)),derivatives=derivative),phase_probe=dict(single_sample_not_training_speedup=True,precision='float64 final model copy',steps=phase,actual_arm_forward_backward_seconds=backward_seconds),outer_Iron_bitwise_unchanged=True,same_process_cold_bitwise=True,fresh_process_cold_bitwise=True,model_sha256=sha(folder/'model.pt'),prediction_sha256=sha(folder/'prediction.npy'),curves_path=str(HERE/(arm+'_CURVES.json')),curves_sha256=sha(HERE/(arm+'_CURVES.json')),seconds=time.monotonic()-at)
        result['arms'][arm]=record;reserve();result.update(min_sampled_available_gib=minfree,max_sampled_own_rss_gib=maxrss,peak_own_rss_gib=peak_rss(),seconds=time.monotonic()-tick);write('REPORT.json',result)
        print(json.dumps(dict(arm=arm,epoch=epoch,internal_gain_vs_W07_min=w07_inner-chosen,seconds=record['seconds'])),flush=True)
    if sha(SOURCE/'contractive_depth.py')!=MODULE_HASH:raise ValueError('Postrun source drift')
    cpu_end=process.cpu_times();result.update(status='ACTUAL_DEV0_PAIRED_ENGINEERING_PASS_PENDING_ROOT_REVIEW',own_cpu_seconds=cpu_end.user+cpu_end.system-cpu_start.user-cpu_start.system)
    write('REPORT.json',result)
    compact={k:v for k,v in result.items() if k not in ('input_hashes','arms')}
    compact['arms']={arm:{k:v for k,v in value.items() if k not in ('physical_mae_gradient_probe','phase_probe')} for arm,value in result['arms'].items()}
    compact['report_sha256']=sha(HERE/'REPORT.json');write('COMPACT.json',compact)
if __name__=='__main__':
    try:main()
    except Exception as error:
        write('ERROR.json',dict(status='ENGINEERING_FAIL_CLOSED',error=str(error),traceback=traceback.format_exc(),outer_scored=False));raise
