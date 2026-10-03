"""Bounded paired original learning_calls. Execution requires root hash gate."""
import os,sys
sys.dont_write_bytecode=True
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import ctypes,hashlib,importlib.util,json,pathlib,subprocess,time
HERE=pathlib.Path(__file__).resolve().parent;SOURCE=HERE.parent;ROOT=SOURCE.parents[1]
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def json_safe(value):
    if isinstance(value,dict):return {key:json_safe(v) for key,v in value.items()}
    if isinstance(value,(list,tuple)):return [json_safe(v) for v in value]
    if value is None or isinstance(value,(str,int,float,bool)):return value
    if type(value).__module__.split('.')[0]=='numpy' and hasattr(value,'tolist'):return json_safe(value.tolist())
    raise TypeError('Unsupported report value '+type(value).__name__)
def write(p,v):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(json_safe(v),indent=2,allow_nan=False)+'\n','utf-8')
def free():
    class S(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ('total','avail','page','availpage','virt','availvirt','extended')]
    s=S();s.length=ctypes.sizeof(s);ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s));return s.avail/2**30
def load(p,name):
    spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def gate():
    g=json.loads((ROOT/'reviews/ADAPTIVE_KNOT_DEPTH_SOURCE_ROOT_REVIEW.json').read_text('utf-8'))
    if g['status']!='ROOT_SOURCE_APPROVED_FOR_ONE_PAIRED_INTERNAL_ENGINEERING' or g['engineering_helper_sha256']!=sha(pathlib.Path(__file__).resolve()) or g['proposal_sha256']!=sha(SOURCE/'PROPOSAL.json'):raise ValueError('Root helper approval')
    for name,digest in g['source_files'].items():
        if sha(SOURCE/name)!=digest:raise ValueError('Root source drift '+name)
    if any(name not in g['source_files'] for name in ('main.py','MODEL_DECISION.md','SYNTHETIC_REPORT.json')):raise ValueError('Incomplete source binding')
    plan=json.loads((SOURCE/'PROPOSAL.json').read_text('utf-8'))
    for name,digest in plan['input_bindings'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Preimport input drift '+name)
    return plan
def child(arm,plan,initial):
    import numpy as np,torch,psutil
    torch.set_num_threads(1);m=load(SOURCE/'main.py','_new_input_graph');p=HERE/'PRIVATE'/arm;p.mkdir(parents=True,exist_ok=True)
    if (p/'START.json').exists():raise ValueError('No implicit fit repeat')
    with (p/'START.json').open('x',encoding='utf-8') as exclusive:
        json.dump(dict(initial_available_gib=initial,arm=arm,pid=os.getpid(),create_time=psutil.Process().create_time(),executable=sys.executable,command=sys.argv,helper_sha256=sha(__file__)),exclusive)
    start=time.monotonic();minimum=initial;process=psutil.Process()
    def callback():
        nonlocal minimum
        available=free();minimum=min(minimum,available)
        if available<5:raise MemoryError('Reserve5GiB')
        if (ROOT/'STOP').exists() or (HERE/'STOP').exists():raise RuntimeError('STOP')
    for name,digest in plan['input_bindings'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Input drift')
    with np.load(ROOT/'data/dataset.npz',allow_pickle=False) as z:x=z['X'].astype(float);names=z['names'].tolist()
    with np.load(ROOT/'data/parents_w07/dev0/predictions.npz',allow_pickle=False) as z:
        indices={k:z[k].astype(int) for k in ('selection_train_idx','selection_valid_idx','train_idx','valid_idx')};parents={k:z[k].copy() for k in ('selection_train_oof','selection_valid_pred','train_oof','valid_pred')}
    a,b,tr,va=[indices[k] for k in ('selection_train_idx','selection_valid_idx','train_idx','valid_idx')]
    if any(len(np.unique(v))!=len(v) or (v<0).any() or (v>=len(x)).any() for v in indices.values()) or np.intersect1d(tr,va).size or np.intersect1d(a,b).size or not np.array_equal(np.sort(np.r_[a,b]),np.sort(tr)):raise ValueError('Partition')
    meta=json.loads((ROOT/'data/parents_w07/dev0/metadata.json').read_text('utf-8'))
    if meta['parent_recipe_hash']!=plan['parent_recipe_hash'] or meta.get('full_training_weights_used') is not False:raise ValueError('Parent legality')
    decoder=load(ROOT/'service_objective/teacher_adapter.py','_selective');y=decoder.selective_targets(ROOT/'data/dataset.npz',len(x),tr.tolist())
    if not np.isnan(y[va]).all() or not np.isfinite(y[tr]).all():raise ValueError('Target boundary')
    worker=load(ROOT/'worker_template.py','_original_worker')
    selected,final=worker.learning_calls(m,{'arm':arm},x,y,parents,names,indices,2026100301,callback=callback)
    if final['diagnostics']['fit_rows']!=len(tr):raise ValueError('Own fit support rebuild')
    write(p/'CURVES.json',dict(selection=selected['curves'],refit=final['curves']))
    write(p/'DIAGNOSTICS.json',dict(selection=selected['diagnostics'],refit=final['diagnostics']))
    if selected['curves'][0]['selection_time_mae_min']!=float(np.abs(parents['selection_valid_pred'][:,1]-y[b,1]).mean()):raise ValueError('Actual exact-parent origin')
    if not np.array_equal(final['prediction'][:,0],parents['valid_pred'][:,0]):raise ValueError('Iron changed')
    old_curves=json.loads((ROOT/plan['prior_common_prefix_curves']).read_text('utf-8'))['selection']
    for now,old in zip(selected['curves'][:122],old_curves):
        if now['epoch']!=old['epoch'] or abs(now['fit_time_mae_min']-old['fit_time_mae_min'])>1e-10 or abs(now['selection_time_mae_min']-old['selection_time_mae_min'])>1e-10:raise ValueError('Original learned warm-prefix mismatch')
    epochs=selected['selected_settings']['epochs']
    if not 0<=epochs<=1601 or len(final['curves'])!=epochs+1 or not 2<=len(selected['curves'])<=1602:raise ValueError('Budget')
    write(p/'CURVES.json',dict(selection=selected['curves'],refit=final['curves']))
    for answer,rows in ((selected,a),(final,tr)):
        expected=m.Prep(x[rows],list(names))
        if expected.state()!=answer['model'].prep.state():raise ValueError('Fit-only prep rebuild')
        if answer['diagnostics']['optimizer_updates']!=max(len(answer['curves'])-2,0):raise ValueError('Optimizer budget path')
    learned=selected['learned_model']
    if learned is None or learned.net is None:raise ValueError('Full learned student missing')
    if learned.net.first.base.shape[0]!=learned.prep.transform(x[a]).shape[1]:raise ValueError('Raw edge input width')
    learned.save(p/'learned_model.pkl');learned_pred=learned.predict(x[b],parents['selection_valid_pred'])
    if not np.array_equal(m.Model.load(p/'learned_model.pkl').predict(x[b],parents['selection_valid_pred']),learned_pred):raise ValueError('Same learned cold')
    np.savez(p/'LEARNED_COLD_INPUT.npz',X=x[b],parent=parents['selection_valid_pred'])
    subprocess.run([sys.executable,'-X','utf8','-B',str(pathlib.Path(__file__).resolve()),'--cold-learned',arm],check=True)
    if not np.array_equal(np.load(p/'LEARNED_FRESH.npy',allow_pickle=False),learned_pred):raise ValueError('Fresh learned cold')
    final['model'].save(p/'model.pkl');same=m.Model.load(p/'model.pkl').predict(x[va],parents['valid_pred'])
    if not np.array_equal(same,final['prediction']):raise ValueError('Same cold')
    np.savez(p/'COLD_INPUT.npz',X=x[va],parent=parents['valid_pred']);np.save(p/'EXPECTED.npy',final['prediction'])
    subprocess.run([sys.executable,'-X','utf8','-B',str(pathlib.Path(__file__).resolve()),'--cold',arm],check=True)
    if not np.array_equal(np.load(p/'FRESH.npy',allow_pickle=False),final['prediction']):raise ValueError('Fresh cold')
    write(p/'CURVES.json',dict(selection=selected['curves'],refit=final['curves']))
    write(p/'REPORT.json',dict(selection_diagnostics=selected['diagnostics'],refit_diagnostics=final['diagnostics'],prep_refit=final['model'].prep.state(),prep_selection=selected['model'].prep.state(),learned_edge_input_width=int(learned.net.first.base.shape[0]),learned_first_spline_norm=float(learned.net.first.coef.detach().norm()),ownfit_target_center=final['model'].center,ownfit_target_scale=final['model'].scale,learned_raw_prep_width=learned.prep.transform(x[a]).shape[1],prep_ownfit_fingerprint=hashlib.sha256(json.dumps(final['model'].prep.state(),sort_keys=True).encode()).hexdigest(),prep_selection_fingerprint=hashlib.sha256(json.dumps(selected['model'].prep.state(),sort_keys=True).encode()).hexdigest()))
    chosen=next(r for r in selected['curves'] if r['epoch']==epochs);parent=selected['curves'][0]['selection_time_mae_min']
    summary=dict(status='ENGINEERING_COMPLETE_LOCAL_ONLY',arm=arm,selected_epoch=epochs,parent_inner_mae_min=parent,selected_inner_mae_min=chosen['selection_time_mae_min'],inner_improvement_min=parent-chosen['selection_time_mae_min'],total_actual_epochs=len(selected['curves'])-1+epochs,minimum_available_gib=minimum,peak_rss_gib=getattr(process.memory_info(),'peak_wset',process.memory_info().rss)/2**30,seconds=time.monotonic()-start,same_cold_exact=True,fresh_cold_exact=True,exact_parent_epoch0=True,iron_unchanged=True,outer_scored=False,outer_labels_decoded=False,benefit_established=False)
    d=[selected['diagnostics'],final['diagnostics']]
    summary.update(total_optimizer_updates=sum(v['optimizer_updates'] for v in d),learned_model_initializations=sum(v['learned_models_initialized'] for v in d),learned_same_fresh_exact=True,learned_persistence_scope='Actual terminal deep checkpoint; separate from selected origin',old_warm_prefix_verified=True,optimization_does_not_prove_generalization=True)
    if summary['total_actual_epochs']>3202 or summary['total_optimizer_updates']>3200 or summary['learned_model_initializations']>2:raise ValueError('Arm budget')
    summary.update(knot_events=sum(len(v['knot_transport_trace']) for v in d),selection_stationarity=selected['diagnostics']['empirical_stationarity_reached'],selection_cap_exhausted=selected['diagnostics']['cap_exhausted'],convergence_proved=False)
    if summary['knot_events']>16:raise ValueError('Transport event cap')
    gate()
    write(HERE/(arm+'_COMPACT.json'),summary);write(p/'MANIFEST.json',{q.name:sha(q) for q in p.iterdir() if q.is_file() and q.name!='MANIFEST.json'})
def main():
    initial=free()
    if initial<5.9:raise MemoryError('Preimport RAM5.9')
    plan=gate()
    if len(sys.argv)==3 and sys.argv[1] in ('--cold','--cold-learned'):
        import numpy as np,torch
        torch.set_num_threads(1);m=load(SOURCE/'main.py','_cold');p=HERE/'PRIVATE'/sys.argv[2]
        if sys.argv[2] not in ('uniform_transport','adaptive_transport'):raise ValueError('Arm')
        learned=sys.argv[1]=='--cold-learned'
        with np.load(p/('LEARNED_COLD_INPUT.npz' if learned else 'COLD_INPUT.npz'),allow_pickle=False) as z:
            if set(z.files)!={'X','parent'}:raise ValueError('Cold includes labels')
            np.save(p/('LEARNED_FRESH.npy' if learned else 'FRESH.npy'),m.Model.load(p/('learned_model.pkl' if learned else 'model.pkl')).predict(z['X'],z['parent']))
        gate()
        return
    if len(sys.argv)==3 and sys.argv[1]=='--arm' and sys.argv[2] in ('uniform_transport','adaptive_transport'):child(sys.argv[2],plan,initial);return
    if len(sys.argv)!=1:raise ValueError('Arguments')
    import psutil
    if (HERE/'START.json').exists():raise ValueError('One bounded launch only')
    with (HERE/'START.json').open('x',encoding='utf-8') as exclusive:
        json.dump(dict(initial_available_gib=initial,cpu_count=os.cpu_count(),pid=os.getpid(),create_time=psutil.Process().create_time(),executable=sys.executable,command=sys.argv,helper_sha256=sha(__file__)),exclusive)
    pending=['uniform_transport','adaptive_transport'];running={};result={}
    while pending or running:
        busy=psutil.cpu_percent(interval=.3)/100*(os.cpu_count() or 1);capacity=min(20,max(0,(os.cpu_count() or 1)-2));available=free()
        if pending and busy+2<=capacity and available>=5.9 and available-1>=5:
            arm=pending.pop(0);log=(HERE/(arm+'.log')).open('w',encoding='utf-8');process=subprocess.Popen([sys.executable,'-X','utf8','-B',str(pathlib.Path(__file__).resolve()),'--arm',arm],stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0));running[arm]=(process,log);write(HERE/(arm+'_PROCESS.json'),dict(pid=process.pid,create_time=psutil.Process(process.pid).create_time(),executable=sys.executable,arm=arm,helper_sha256=sha(__file__)))
        for arm,(process,log) in list(running.items()):
            code=process.poll()
            if code is not None:
                log.close();del running[arm];result[arm]=dict(exit_code=code)
                if code==0:result[arm]['summary']=json.loads((HERE/(arm+'_COMPACT.json')).read_text('utf-8'))
        if pending and not running and (busy+2>capacity or available<5.9 or available-1<5):break
        if running:time.sleep(2)
    gate()
    write(HERE/'COMPACT.json',dict(status='ENGINEERING_COMPLETE' if not pending and all(v['exit_code']==0 for v in result.values()) else 'INCOMPLETE',results=result,pending=pending,outer_scored=False))
if __name__=='__main__':main()
