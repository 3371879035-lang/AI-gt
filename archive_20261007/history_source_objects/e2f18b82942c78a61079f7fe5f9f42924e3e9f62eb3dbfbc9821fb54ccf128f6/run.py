"""P11 source-only engineering plan; execution needs exact root hash approval.

Two independent native-one-thread children, each selection then own-fit refit.
No outer targets decoded, scored, or passed to any model. Not formal evidence.
"""
import os,sys
sys.dont_write_bytecode=True
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import copy,ctypes,hashlib,importlib.util,json,pathlib,subprocess,time,types
HERE=pathlib.Path(__file__).resolve().parent
SOURCE=HERE.parent
ROOT=SOURCE.parents[1]
ARMS=('value_only','sobolev')
SEED=2026100301
MODULE_HASH='d6ac92d776c3cd8f851367901ee56aff52921aa8502eaea450ff15bc2d1ef73f'
GATE=ROOT/'reviews/SOBOLEV_COMPONENT_SOURCE_ROOT_REVIEW.json'
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def write(p,v):
    p=pathlib.Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n','utf-8')
def free():
    class S(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ('total','available','page','available_page','virtual','available_virtual','extended')]
    s=S();s.length=ctypes.sizeof(s)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)):raise OSError('RAM')
    return s.available/2**30
def load(p,name):
    spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def approval():
    gate=json.loads(GATE.read_text('utf-8'))
    if gate['status']!='ROOT_SOURCE_APPROVED_FOR_ONE_PAIRED_INTERNAL_ENGINEERING':raise ValueError('Root approval missing')
    if gate['engineering_helper_sha256']!=sha(HERE/'run.py') or gate['engineering_source_plan_sha256']!=sha(HERE/'SOURCE_PLAN.json'):raise ValueError('Root helper/plan hash mismatch')
    if sha(SOURCE/'sobolev_component.py')!=MODULE_HASH:raise ValueError('Main source drift')
    for name,digest in gate['source_files'].items():
        if sha(SOURCE/name)!=digest:raise ValueError('Source gate drift '+name)
    if gate['source_files'].get('sobolev_component.py')!=MODULE_HASH or gate['source_files'].get('SYNTHETIC_REPORT.json')!=sha(SOURCE/'SYNTHETIC_REPORT.json'):raise ValueError('Incomplete root binding')
    plan=json.loads((HERE/'SOURCE_PLAN.json').read_text('utf-8'))
    if plan['budget']!={'arms':2,'fits_per_arm':2,'total_fits':4,'pretrain_epochs_per_fit':80,'fine_epochs_per_fit_max':180,'total_epochs_max':1040}:raise ValueError('Engineering budget mismatch')
    return plan
def arm_run(arm,initial,plan):
    import numpy as np,torch,psutil
    torch.set_num_threads(1)
    try:torch.set_num_interop_threads(1)
    except RuntimeError:pass
    mod=load(SOURCE/'sobolev_component.py','_p11_component')
    process=psutil.Process();tick=time.monotonic();minimum=initial;callbacks=0
    private=HERE/'PRIVATE'/arm;private.mkdir(parents=True,exist_ok=True)
    if (private/'START.json').exists():raise ValueError('Arm already started; no implicit rescue/repeat')
    write(private/'START.json',dict(arm=arm,initial_available_gib=initial,source_sha256=MODULE_HASH))
    def reserve():
        nonlocal minimum,callbacks
        callbacks+=1;available=free();minimum=min(minimum,available)
        if available<5:raise MemoryError('5GiB runtime reserve')
        if (ROOT/'STOP').exists() or (HERE/'STOP').exists():raise RuntimeError('STOP requested')
    for relative,digest in plan['input_bindings'].items():
        if sha(ROOT/relative)!=digest:raise ValueError('Input binding drift '+relative)
    meta=json.loads((ROOT/'data/parents_w07/dev0/metadata.json').read_text('utf-8'))
    if meta['parent_recipe_hash']!=plan['parent_recipe_hash'] or meta.get('full_training_weights_used') is not False:raise ValueError('Illegal parent')
    with np.load(ROOT/'data/dataset.npz',allow_pickle=False) as packet:
        x=packet['X'].astype(float);names=packet['names'].tolist()
    protocol=json.loads((ROOT/'data/protocol.json').read_text('utf-8'))
    if names!=protocol['feature_names'] or len(x)!=protocol['rows']:raise ValueError('Schema')
    with np.load(ROOT/'data/parents_w07/dev0/predictions.npz',allow_pickle=False) as packet:
        indices={k:packet[k].astype(int) for k in ('selection_train_idx','selection_valid_idx','train_idx','valid_idx')}
        parents={k:packet[k].copy() for k in ('selection_train_oof','selection_valid_pred','train_oof','valid_pred')}
    a,b,tr,va=[indices[k] for k in ('selection_train_idx','selection_valid_idx','train_idx','valid_idx')]
    if any(len(np.unique(v))!=len(v) or (v<0).any() or (v>=len(x)).any() for v in indices.values()) or np.intersect1d(tr,va).size or np.intersect1d(a,b).size or not np.array_equal(np.sort(np.r_[a,b]),np.sort(tr)):raise ValueError('Partitions')
    decoder=load(ROOT/'service_objective/teacher_adapter.py','_p11_selective_targets')
    y=decoder.selective_targets(ROOT/'data/dataset.npz',len(x),tr.tolist())
    if not np.isnan(y[va]).all() or not np.isfinite(y[tr]).all():raise ValueError('Selective target scope')
    warm=json.loads((ROOT/'data/warm_experts/dev0/manifest.json').read_text('utf-8'))
    teacher_identity={}
    for stage,fit,query in (('selection',a,b),('refit',tr,va)):
        item=warm[stage]
        if not np.array_equal(item['fit_idx'],fit) or not np.array_equal(item['query_idx'],query) or len(item['entries'])!=13:raise ValueError('Warm scope')
        teacher_identity[stage]=[]
        for e in item['entries']:
            for p,h in (('checkpoint_path','checkpoint_sha256'),('source_path','source_sha256'),('metadata_path','metadata_sha256')):
                if sha(e[p])!=e[h]:raise ValueError('Teacher drift')
            tm=json.loads(pathlib.Path(e['metadata_path']).read_text('utf-8'))
            if tm['fit_idx']!=fit.tolist() or tm.get('evaluation_labels_used') is not False:raise ValueError('Teacher identity')
            teacher_identity[stage].append(dict(checkpoint_sha256=e['checkpoint_sha256'],source_sha256=e['source_sha256'],metadata_sha256=e['metadata_sha256'],fit_index_sha256=hashlib.sha256(np.asarray(fit,dtype='<i8').tobytes()).hexdigest(),fit_rows=len(fit),query_overlap=0))
    worker=load(ROOT/'worker_template.py','_p11_original_worker')
    inner_parent=float(np.abs(parents['selection_valid_pred'][:,1]-y[b,1]).mean())
    # Cache only outer inputs and supplied parent; cold subprocess cannot read y.
    np.savez(private/'COLD_INPUT.npz',X=x[va],parent=parents['valid_pred'])
    probes=[];phase_states={};preparation={};phase_times=[]
    original_fit=mod.fit_predict
    def audited_fit(*args,**kwargs):
        start=time.monotonic();stage='selection' if kwargs.get('selection_y') is not None else 'refit'
        config,fitx=args[0],args[1]
        # Fresh stage construction before learning validates physical original serving.
        teacher=mod.Teacher.from_entries(config,names)
        sample=np.asarray(fitx)[:8]
        query_sample=np.asarray(args[4])[:8]
        replay_checks=[]
        for where,rows in (('fit',sample),('query_inputs_only',query_sample)):
            reference=np.zeros(len(rows),float)
            for item in teacher.states:
                scope=types.ModuleType('_p11_original_replay');exec(compile(item['source_bytes'].decode('utf-8-sig'),'<original_frozen>','exec'),scope.__dict__)
                reference+=item['coefficient']*decoder.replay(item['checkpoint'],scope,rows,names)
            with torch.no_grad():actual=teacher(torch.tensor(rows,dtype=torch.float64)).numpy()
            error=float(np.max(np.abs(reference-actual)))
            if error>1e-5:raise ValueError('Original13 component serving mismatch')
            replay_checks.append(dict(scope=where,rows=len(rows),max_absolute_min=error,tolerance_min=1e-5))
        prep=mod.Prep(fitx,names);numerical=prep.numeric
        # Structural finite differences at actual frozen weights, double copy.
        # Native-float32 original serving agreement was measured separately above.
        derivative_teacher=copy.deepcopy(teacher).double()
        q=torch.tensor(sample[:4],dtype=torch.float64,requires_grad=True)
        analytic=torch.autograd.grad(derivative_teacher(q).sum(),q)[0][:,numerical]*q.new_tensor(prep.scale)
        fd=[]
        for j,scale in zip(numerical,prep.scale):
            delta=1e-5*float(scale);plus=q.detach().clone();minus=q.detach().clone();plus[:,j]+=delta;minus[:,j]-=delta
            with torch.no_grad():fd.append((derivative_teacher(plus)-derivative_teacher(minus))/(2e-5))
        finite=torch.stack(fd,1);jac_error=float((finite-analytic).abs().max());jac_relative=jac_error/max(1.,float(analytic.abs().max()))
        if jac_relative>1e-5:raise ValueError('Teacher numerical input Jacobian FD')
        preparation[stage]=dict(rows=len(fitx),center=prep.center.tolist(),scale=prep.scale.tolist(),categories=prep.categories)
        probes.append(dict(stage=stage,component_serving=replay_checks,teacher_jacobian_double_copy_max_abs=jac_error,teacher_jacobian_relative=jac_relative,teacher_native_dtype=str(next(teacher.experts[0].parameters()).dtype),fd_precision='float64 copy of actual frozen weights; original float32 serving checked independently'))
        del teacher,derivative_teacher
        # Instrument fixed learner clocks without changing updates or labels.
        original_predict=mod.Model.predict;pre_seen=False
        def observed_predict(model,*pa,**pk):
            nonlocal pre_seen
            if not pre_seen:
                pre_seen=True;phase_states[stage]=dict(prelearning=retention(model,fitx))
            return original_predict(model,*pa,**pk)
        mod.Model.predict=observed_predict
        try:out=original_fit(*args,**kwargs)
        finally:mod.Model.predict=original_predict
        phase_states[stage]['selected_or_refit']=retention(out['model'],fitx)
        phase_times.append(dict(stage=stage,seconds=time.monotonic()-start))
        return out
    def retention(model,fitx):
        reserve();rows=np.asarray(fitx);raw=torch.tensor(rows,dtype=torch.float64)
        truth,goal=mod.targets(model.teacher,raw,model.prep,reserve)
        values=[];gradients=[]
        for start in range(0,len(rows),32):
            reserve();q=raw[start:start+32].clone().requires_grad_(True);v=model.component(q).double()
            g=torch.autograd.grad(v.sum(),q)[0][:,model.prep.numeric]*q.new_tensor(model.prep.scale)
            values.append(v.detach());gradients.append(g.detach())
        value=torch.cat(values);gradient=torch.cat(gradients)
        return dict(value_mae_min=float((value-truth).abs().mean()),normalized_value_mse=float(((value-truth)/model.scale).square().mean()),normalized_jacobian_mse=float(((gradient-goal)/model.scale).square().mean()),teacher_jacobian_rms=float(goal.square().mean().sqrt()),student_jacobian_rms=float(gradient.square().mean().sqrt()),fit_rows=len(rows))
    mod.fit_predict=audited_fit
    selected,final=worker.learning_calls(mod,{'arm':arm},x,y,parents,names,indices,SEED,warm_manifest=warm,callback=reserve)
    # Mixed student parameter / input derivative at real final trained weights.
    double=copy.deepcopy(final['model']);double.student.double()
    def mixed_cost():
        reserve()
        q=torch.tensor(x[tr[:4]],dtype=torch.float64,requires_grad=True);v=double.component(q)
        grad=torch.autograd.grad(v.sum(),q,create_graph=True)[0][:,double.prep.numeric]*q.new_tensor(double.prep.scale)
        return (grad/double.scale).square().mean()
    parameter=double.student.head.weight;gradient=torch.autograd.grad(mixed_cost(),parameter)[0]
    flat=int(gradient.abs().argmax());ij=(flat//parameter.shape[1],flat%parameter.shape[1]);old=float(parameter[ij].detach());epsilon=1e-6
    with torch.no_grad():parameter[ij]=old+epsilon
    plus=float(mixed_cost().detach())
    with torch.no_grad():parameter[ij]=old-epsilon
    minus=float(mixed_cost().detach())
    with torch.no_grad():parameter[ij]=old
    fd=(plus-minus)/(2*epsilon);ag=float(gradient[ij]);error=abs(fd-ag);relative=error/max(1.,abs(ag))
    if relative>1e-5:raise ValueError('Mixed student derivative FD')
    if len(selected['diagnostics']['pretraining_curves'])!=80 or len(final['diagnostics']['pretraining_curves'])!=80:raise ValueError('Prelearning budget')
    epochs=int(selected['selected_settings']['epochs'])
    if not 0<=epochs<=180 or final['selected_settings']['epochs']!=epochs:raise ValueError('Fixed refit budget')
    if len(selected['curves'])>181 or len(final['curves'])!=epochs+1:raise ValueError('Curve completeness')
    if preparation['refit']['rows']!=len(tr) or final['diagnostics']['fit_rows']!=len(tr) or final['diagnostics']['query_labels_in_fit'] is not False:raise ValueError('Own fit rebuild')
    expected_refit=hashlib.sha256(np.asarray(tr,dtype='<i8').tobytes()).hexdigest()
    if any(s['fit_idx_hash']!=expected_refit for s in final['model'].teacher.states):raise ValueError('Final teacher own-fit identity')
    if any(s['fit_idx_hash']==expected_refit for s in selected['model'].teacher.states):raise ValueError('Selection teacher incorrectly reused as own-fit')
    if not np.array_equal(final['prediction'][:,0],parents['valid_pred'][:,0]):raise ValueError('Iron changed')
    artifact=private/'model.pt';final['model'].save(artifact)
    same=mod.Model.load(artifact).predict(x[va],parents['valid_pred']);np.save(private/'EXPECTED.npy',final['prediction'])
    if not np.array_equal(same,final['prediction']):raise ValueError('Same process cold mismatch')
    cold=subprocess.run([sys.executable,'-X','utf8','-B',str(HERE/'run.py'),'--cold',arm],check=True)
    fresh=np.load(private/'FRESH.npy',allow_pickle=False)
    if not np.array_equal(fresh,final['prediction']):raise ValueError('Fresh process cold mismatch')
    chosen=next(row for row in selected['curves'] if row['epoch']==epochs)
    write(private/'CURVES.json',dict(selection_fine=selected['curves'],refit_fine=final['curves'],selection_prelearning=selected['diagnostics']['pretraining_curves'],refit_prelearning=final['diagnostics']['pretraining_curves']))
    write(private/'REPORT.json',dict(teacher_identity=teacher_identity,preparation=preparation,probes=probes,retention=phase_states,phase_times=phase_times,mixed_student_derivative=dict(analytic=ag,finite_difference=fd,max_abs=error,relative=relative,precision='float64 copy of actual trained weights'),selection_diagnostics=selected['diagnostics'],refit_diagnostics=final['diagnostics']))
    compact=dict(status='ENGINEERING_COMPLETE_LOCAL_ONLY',arm=arm,fold='dev0',selected_epoch=epochs,parent_inner_mae_min=inner_parent,selected_inner_mae_min=chosen['selection_time_mae_min'],inner_improvement_min=inner_parent-chosen['selection_time_mae_min'],outer_targets_decoded=False,outer_scored=False,iron_unchanged=True,same_cold_exact=True,fresh_cold_exact=True,teacher_count=13,teacher_coefficient_mass=.4276785714285714,teacher_scope='in-fit13; not full19; not honest OOF',prelearning_epochs_per_fit=80,total_actual_epochs=160+(len(selected['curves'])-1)+epochs,retention=phase_states,teacher_serving_max_abs_min=max(v['max_absolute_min'] for p in probes for v in p['component_serving']),teacher_fd_relative_max=max(p['teacher_jacobian_relative'] for p in probes),student_mixed_fd_relative=relative,phase_times=phase_times,available_min_gib=minimum,rss_gib=process.memory_info().rss/2**30,peak_rss_gib=getattr(process.memory_info(),'peak_wset',process.memory_info().rss)/2**30,resource_callbacks=callbacks,seconds=time.monotonic()-tick,benefit_established=False)
    if compact['total_actual_epochs']>520:raise ValueError('Arm epoch cap')
    write(HERE/(arm+'_COMPACT.json'),compact)
    write(private/'ARTIFACT_MANIFEST.json',{p.name:sha(p) for p in private.iterdir() if p.is_file() and p.name!='ARTIFACT_MANIFEST.json'})
def cold_run(arm):
    import numpy as np,torch
    torch.set_num_threads(1);mod=load(SOURCE/'sobolev_component.py','_p11_cold');private=HERE/'PRIVATE'/arm
    with np.load(private/'COLD_INPUT.npz',allow_pickle=False) as packet:
        if set(packet.files)!={'X','parent'}:raise ValueError('Cold packet includes unapproved fields')
        prediction=mod.Model.load(private/'model.pt').predict(packet['X'],packet['parent'])
    np.save(private/'FRESH.npy',prediction)
    write(private/'COLD_RESOURCE.json',dict(final_available_gib=free(),labels_present=False,native_threads=1))
def launch(plan,initial):
    import psutil
    if (HERE/'LAUNCH_STARTED.json').exists():raise ValueError('One bounded engineering launch only')
    write(HERE/'LAUNCH_STARTED.json',dict(initial_available_gib=initial,logical_cpus=os.cpu_count(),plan_sha256=sha(HERE/'SOURCE_PLAN.json')))
    pending=list(ARMS);running={};results={};minimum=initial;last_print=0.;measurements=[]
    while pending or running:
        available=free();minimum=min(minimum,available)
        busy=psutil.cpu_percent(interval=.25)/100*(os.cpu_count() or 1)
        foreign=max(0.,busy-len(running));capacity=min(20,(os.cpu_count() or 1)-2)
        measurements.append(dict(elapsed=time.monotonic(),available_gib=available,estimated_busy_cores=busy,own_running=len(running)))
        if pending and foreign+len(running)+1<=capacity and available>=5.9 and available-1.0>=5:
            arm=pending.pop(0);log=(HERE/(arm+'_WORKER.log')).open('w',encoding='utf-8')
            process=subprocess.Popen([sys.executable,'-X','utf8','-B',str(HERE/'run.py'),'--arm',arm],stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            running[arm]=(process,log)
        for arm,(process,log) in list(running.items()):
            code=process.poll()
            if code is not None:
                log.close();del running[arm];results[arm]=dict(exit_code=code)
                if code==0:results[arm]['summary']=json.loads((HERE/(arm+'_COMPACT.json')).read_text('utf-8'))
        if pending and not running and (foreign+1>capacity or available<5.9 or available-1<5):
            write(HERE/'COMPACT.json',dict(status='DEFERRED_RESOURCE_REMAINING_ARMS',pending=pending,results=results,available_gib=available));break
        if time.monotonic()-last_print>40:
            print(json.dumps(dict(running=list(running),pending=pending,available_gib=available)),flush=True);last_print=time.monotonic()
        if running:time.sleep(2)
    write(HERE/'RESOURCE_MEASUREMENTS.json',dict(initial_available_gib=initial,minimum_available_gib=minimum,measurements=measurements,native_threads_per_worker=1,core_cap=20,reserve_gib=5))
    write(HERE/'COMPACT.json',dict(status='ENGINEERING_FINISHED' if not pending and all(v['exit_code']==0 for v in results.values()) else 'INCOMPLETE_OR_FAILED',results=results,pending=pending,outer_scored=False,benefit_established=False))
def main():
    initial=free()
    if initial<5.9:raise MemoryError('DEFERRED_PREIMPORT_RAM '+str(initial))
    plan=approval()
    if len(sys.argv)==1:launch(plan,initial)
    elif len(sys.argv)==3 and sys.argv[1]=='--arm' and sys.argv[2] in ARMS:arm_run(sys.argv[2],initial,plan)
    elif len(sys.argv)==3 and sys.argv[1]=='--cold' and sys.argv[2] in ARMS:cold_run(sys.argv[2])
    else:raise ValueError('Arguments')
if __name__=='__main__':main()
