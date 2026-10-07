"""One dev0 paired cold-Iron internal run; explicit root helper gate required.

Original worker selection/own-refit, train-only target decoder, no outer score.
Budget four fits and at most720 training epochs. No repeated synthetic run.
"""
import os,sys
sys.dont_write_bytecode=True
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import copy,ctypes,hashlib,importlib.util,json,pathlib,subprocess,time,traceback,types
HERE=pathlib.Path(__file__).resolve().parent;SOURCE=HERE.parent;ROOT=SOURCE.parents[1]
MODULE_HASH='50494d74f82ad8af930ca9cb015f6a0be70ec303cc81528f6dd6a28a52b6c6b7'
SEED=2026100301
CONFIG=dict(channels=24,degree=8,max_epochs=180,patience=25,batch_size=128,lr=.001,weight_decay=.001)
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
def main():
    initial=free()
    if initial<5.9:raise RuntimeError('DEFERRED_PREIMPORT_RAM '+str(initial))
    gp=ROOT/'reviews/BERNSTEIN_IRON_SOURCE_ROOT_REVIEW.json';gate=json.loads(gp.read_text('utf-8'))
    if gate.get('status')!='ROOT_SOURCE_APPROVED_FOR_ONE_PAIRED_INTERNAL_ENGINEERING' or gate.get('actual_training_authorized') is not True:raise ValueError('Root actual helper approval absent')
    if gate.get('engineering_helper_sha256')!=sha(HERE/'run.py'):raise ValueError('Root helper hash gate')
    for name,h in gate['source_files'].items():
        if sha(SOURCE/name)!=h:raise ValueError('Gated source drift '+name)
    if sha(SOURCE/'bernstein_iron.py')!=MODULE_HASH:raise ValueError('Model source drift')
    before_import=free()
    if before_import<5.9:raise RuntimeError('DEFERRED_EXACT_PREIMPORT_RAM '+str(before_import))
    import numpy as np,torch,psutil
    torch.set_num_threads(1);mod=load(SOURCE/'bernstein_iron.py','_cold_bernstein_iron');me=psutil.Process()
    def rss():return me.memory_info().rss/2**30
    def peak():return getattr(me.memory_info(),'peak_wset',me.memory_info().rss)/2**30
    if len(sys.argv)>1:
        if len(sys.argv)!=3 or sys.argv[1]!='--cold' or sys.argv[2] not in ('signed','monotone'):raise ValueError('Cold arguments')
        arm=sys.argv[2];m=mod.Model.load(HERE/arm/'model.pt')
        pred=m.predict(np.load(HERE/'outer_X.npy',allow_pickle=False),np.load(HERE/'outer_parent.npy',allow_pickle=False));np.save(HERE/arm/'fresh.npy',pred)
        write(arm+'_FRESH_RESOURCE.json',dict(initial_available_gib=initial,exact_preimport_gib=before_import,final_available_gib=free(),rss_gib=rss(),peak_rss_gib=peak(),targets_loaded=False));return
    if (HERE/'REPORT.json').exists():raise ValueError('Never repeat an existing actual paired run')
    bindings={ROOT/'worker_template.py':'b59f109a5a4bbf8d947f1f24ed8f9ced4b77912bb5bf897802e7783ef14faa51',ROOT/'data/dataset.npz':'bb67ba7d846f9f0cd8fb3930b02cdab968a2c7f022ff322d5d8fb2a1d9d28841',ROOT/'data/protocol.json':'f95e0375746ebe7ab5c9f0f6e8837eafcadb4bad50f272b4ee31bba1a7227abd',ROOT/'data/parents_w07/dev0/predictions.npz':'359dd541c0391db5c7c445bae4ca0ef0248e9d73e55cce2ea6db5324c7ad891e',ROOT/'data/parents_w07/dev0/metadata.json':'afb9961381bf4cd242349a34146af036590396fc15835583a988b36a54a47434',ROOT/'service_objective/teacher_adapter.py':'2b83341b84f5badb28b2e5523872ba4acc7c3df6173e8c1bc89ff5b0a1e2ee42'}
    for p,h in bindings.items():
        if sha(p)!=h:raise ValueError('Input hash drift '+str(p))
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
        if (ROOT/'STOP').exists():raise RuntimeError('Explicit session STOP')
        if time.monotonic()-last>=45:
            last=time.monotonic();print(json.dumps(dict(phase='BERNSTEIN_IRON_actual_internal',seconds=last-tick,min_ram_gib=minfree)),flush=True)
    def actual_shape(m,fitx,fity):
        reserve();z,cat=m.prep.transform(fitx)
        with torch.random.fork_rng():
            torch.manual_seed(SEED);base=mod.Net(z.shape[1],cat.shape[1],m.c);base.normalize_from_fit(torch.from_numpy(z))
        normalizer_identical=torch.equal(base.channel_center,m.net.channel_center) and torch.equal(base.channel_scale,m.net.channel_scale)
        if not normalizer_identical:raise ValueError('Channel normalization is not initial own-fit X')
        if m.scale!=float(np.median(fity[:,0])):raise ValueError('Ownfit target median mismatch')
        delta={n:float(torch.linalg.vector_norm(v.detach()-dict(base.named_parameters())[n].detach())) for n,v in m.net.named_parameters()}
        probe=copy.deepcopy(m.net).double().eval();u=torch.linspace(.0001,.9999,65,dtype=torch.float64)[:,None].repeat(1,m.c['channels']).requires_grad_(True)
        derivative=torch.autograd.grad(probe.channel_at(u).sum(),u)[0];increments=probe.increments().detach()
        if m.c['arm']=='monotone' and (float(increments.min())<=0 or float(derivative.min())<-1e-10):raise ValueError('Monotone shape invariant violated')
        n=min(64,len(z));tx=torch.from_numpy(z[:n]).double();tc=torch.from_numpy(cat[:n]).double();truth=torch.tensor(fity[:n,0],dtype=torch.float64);checks=[]
        for label,param,index in [('direction',probe.direction.weight,(0,0)),('increment',probe.raw_increment,(0,0)),('head',probe.head.weight,(0,0))]:
            reserve();loss=(m.scale*probe(tx,tc)-truth).abs().mean();grad=torch.autograd.grad(loss,param)[0];value=float(param[index].detach());eps=1e-5
            with torch.no_grad():param[index]=value+eps
            plus=(m.scale*probe(tx,tc)-truth).abs().mean().detach()
            with torch.no_grad():param[index]=value-eps
            minus=(m.scale*probe(tx,tc)-truth).abs().mean().detach()
            with torch.no_grad():param[index]=value
            analytical=float(grad[index]);finite=float((plus-minus)/(2*eps));error=abs(analytical-finite)
            if error>1e-5+1e-4*max(abs(analytical),abs(finite)):raise ValueError('Actual physical gradient probe mismatch '+label)
            checks.append(dict(parameter=label,gradient_norm=float(torch.linalg.vector_norm(grad)),analytic=analytical,finite_difference=finite,error=error))
        reserve()
        return dict(fit_rows=len(fitx),ownfit_target_median_t=m.scale,ownfit_target_mean_t=float(fity[:,0].mean()),normalizer_matches_ownfit_initial_X=True,prep_center_sha256=hashlib.sha256(m.prep.center.tobytes()).hexdigest(),channel_center_sha256=hashlib.sha256(m.net.channel_center.numpy().tobytes()).hexdigest(),channel_scale_sha256=hashlib.sha256(m.net.channel_scale.numpy().tobytes()).hexdigest(),parameter_L2_motion=delta,minimum_increment=float(increments.min()),negative_increment_count=int((increments<0).sum()),minimum_ridge_derivative=float(derivative.min()),negative_ridge_derivative_grid_count=int((derivative<-1e-10).sum()),physical_gradient_probe=dict(rows=n,precision='float64 copy at actual final state; no additional fit',derivatives=checks))
    baseline=float(np.abs(parents['selection_valid_pred'][:,0]-y[b,0]).mean())
    result=dict(status='ACTUAL_PAIRED_INTERNAL_STARTED',seed=SEED,module_sha256=MODULE_HASH,helper_sha256=sha(HERE/'run.py'),source_gate_sha256=sha(gp),input_hashes={str(p):h for p,h in bindings.items()},budget=dict(fits=4,max_total_epochs=720),selection_W07_iron_mae_t=baseline,cold_epoch0_not_W07=True,initial_available_gib=initial,exact_preimport_gib=before_import,outer_targets_decoded=False,outer_scored=False,arms={});write('REPORT.json',result)
    total_epochs=0
    for arm in ('signed','monotone'):
        reserve();start=time.monotonic();folder=HERE/arm;folder.mkdir(exist_ok=True);phases={}
        def instrument(*args,**kwargs):
            phase='selection' if kwargs.get('selection_y') is not None else 'refit';pt=time.monotonic();kwargs['callback']=reserve
            r=mod.fit_predict(*args,**kwargs);phases[phase]=dict(seconds=time.monotonic()-pt,fit_rows=len(args[1]),query_rows=len(args[4]),executed_epochs=r['curves'][-1]['epoch']);return r
        selected,final=worker.learning_calls(types.SimpleNamespace(fit_predict=instrument),{**CONFIG,'arm':arm},x,y,parents,names,indices,SEED,callback=reserve)
        if not np.isnan(y[va]).all() or not np.isfinite(final['prediction']).all() or (final['prediction']<=0).any() or not np.array_equal(final['prediction'][:,1],parents['valid_pred'][:,1]):raise ValueError('Final physical/Time boundary')
        total_epochs+=sum(v['executed_epochs'] for v in phases.values())
        if total_epochs>720 or len(final['curves'])!=selected['selected_settings']['epochs']+1:raise ValueError('Fixed budget/refit epoch')
        changed=parents['valid_pred'].copy();changed[:,0]=99999.
        if not np.array_equal(final['model'].predict(x[va],changed),final['prediction']):raise ValueError('Parent Iron numerical dependence')
        shape_selection=actual_shape(selected['model'],x[a],y[a]);shape_refit=actual_shape(final['model'],x[tr],y[tr])
        selected['model'].save(folder/'selection_model.pt');final['model'].save(folder/'model.pt')
        same=mod.Model.load(folder/'model.pt').predict(x[va],parents['valid_pred'])
        if not np.array_equal(same,final['prediction']):raise ValueError('Same-process cold mismatch')
        np.save(folder/'prediction.npy',final['prediction']);reserve()
        if free()<5.9:raise RuntimeError('DEFERRED_FRESH_CHILD_RAM')
        child=subprocess.run([sys.executable,'-X','utf8','-B',str(HERE/'run.py'),'--cold',arm],cwd=HERE,capture_output=True,text=True,encoding='utf-8')
        write(arm+'_COLD_PROCESS.json',dict(returncode=child.returncode,stdout=child.stdout,stderr=child.stderr))
        if child.returncode or not np.array_equal(np.load(folder/'fresh.npy',allow_pickle=False),final['prediction']):raise ValueError('Fresh cold mismatch '+child.stderr)
        epoch=selected['selected_settings']['epochs'];chosen=next(v['selection_iron_mae_t'] for v in selected['curves'] if v['epoch']==epoch)
        curves=dict(selection=selected['curves'],refit=final['curves'],selection_diagnostics=selected['diagnostics'],refit_diagnostics=final['diagnostics']);write(arm+'_CURVES.json',curves)
        record=dict(selected_settings=selected['selected_settings'],cold_epoch0_iron_mae_t=selected['curves'][0]['selection_iron_mae_t'],selected_iron_mae_t=chosen,internal_gain_vs_W07_t=baseline-chosen,internal_gain_vs_cold_epoch0_t=selected['curves'][0]['selection_iron_mae_t']-chosen,shape_selection=shape_selection,shape_refit=shape_refit,phase_costs=phases,Time_bitwise_exact_parent=True,parent_Iron_numerically_unused=True,same_cold_bitwise=True,fresh_cold_bitwise=True,selection_model_sha256=sha(folder/'selection_model.pt'),model_sha256=sha(folder/'model.pt'),prediction_sha256=sha(folder/'prediction.npy'),curves_sha256=sha(HERE/(arm+'_CURVES.json')),seconds=time.monotonic()-start)
        result['arms'][arm]=record;reserve();result.update(min_sampled_available_gib=minfree,max_sampled_rss_gib=maxrss,peak_own_rss_gib=peak(),seconds=time.monotonic()-tick,total_executed_epochs=total_epochs);write('REPORT.json',result)
        print(json.dumps(dict(arm=arm,selected_epoch=epoch,internal_gain_vs_W07_t=baseline-chosen,seconds=record['seconds'])),flush=True)
    for name,h in gate['source_files'].items():
        if sha(SOURCE/name)!=h:raise ValueError('Postrun gated source drift '+name)
    endcpu=me.cpu_times();result.update(status='ACTUAL_DEV0_PAIRED_ENGINEERING_PASS_PENDING_ROOT_REVIEW',own_cpu_seconds=endcpu.user+endcpu.system-cpu_start.user-cpu_start.system);write('REPORT.json',result)
    compact={k:v for k,v in result.items() if k not in ('input_hashes','arms')};compact['report_sha256']=sha(HERE/'REPORT.json')
    compact['arms']={arm:{k:v for k,v in r.items() if k not in ('shape_selection','shape_refit')} for arm,r in result['arms'].items()};write('COMPACT.json',compact)
if __name__=='__main__':
    try:main()
    except Exception as error:
        write('ERROR.json',dict(status='ENGINEERING_FAIL_CLOSED_NOT_SCIENTIFIC_NEGATIVE',error=str(error),traceback=traceback.format_exc(),outer_scored=False));raise
