"""One paired original learning_calls; official access requires explicit root gate."""
import os,sys,ctypes,pathlib,hashlib,json,importlib.util,subprocess,time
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
def write(p,v):p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def load(p,name):
    spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def gate():
    p=H/'ROOT_GATE.json'
    if not p.exists():raise ValueError('No root gate: official execution prohibited')
    g=json.loads(p.read_text(encoding='utf-8-sig'))
    if g['status']!='ROOT_APPROVED_ONE_PAIRED_INTERNAL_ENGINEERING' or g['helper_sha256']!=sha(__file__):raise ValueError('Root gate identity')
    for rel,digest in g['source_files'].items():
        target=(P/rel).resolve()
        if not target.is_relative_to(P.resolve()) or sha(target)!=digest:raise ValueError('Source drift '+rel)
    for rel,digest in g['input_bindings'].items():
        target=(R/rel).resolve()
        if not target.is_relative_to(R.resolve()) or sha(target)!=digest:raise ValueError('Input drift '+rel)
    required={'source.py','protocol.json','adapter/main.py','adapter/run.py','adapter/SYNTHETIC_REPORT.json'}
    if not required.issubset(g['source_files']):raise ValueError('Incomplete source gate')
    needed={'data/dataset.npz','data/protocol.json','data/parents_w07/dev0/predictions.npz','data/parents_w07/dev0/metadata.json','worker_template.py','service_objective/teacher_adapter.py'}
    if not needed.issubset(g['input_bindings']):raise ValueError('Incomplete inputs')
    return g

def persist_and_cold(m,directory,label,model,x,parent):
    """Save all recovery evidence before asserting either cold equivalence."""
    import numpy as np
    model.save(directory/(label+'.pt'))
    expected=model.predict(x,parent)
    np.savez(directory/(label+'_INPUT.npz'),X=x,parent=parent)
    np.save(directory/(label+'_EXPECTED.npy'),expected)
    same=m.Model.load(directory/(label+'.pt')).predict(x,parent)
    np.save(directory/(label+'_SAME.npy'),same)
    subprocess.run([sys.executable,'-X','utf8','-B',str(H/'run.py'),'--cold',str(directory),label],check=True)
    fresh=np.load(directory/(label+'_FRESH.npy'),allow_pickle=False)
    if not np.array_equal(same,expected) or not np.array_equal(fresh,expected):raise ValueError(label+' same-order cold mismatch')
    perm=np.arange(len(x))[::-1];reordered=model.predict(x[perm],parent[perm])[np.argsort(perm)]
    np.save(directory/(label+'_REORDERED.npy'),reordered)
    scale=max(1.,model.scale,float(np.abs(expected).max(initial=0)),float(np.abs(parent).max(initial=0)))
    tolerance=32*np.finfo(np.float32).eps*scale
    error=float(np.abs(reordered-expected).max(initial=0))
    if error>tolerance:raise ValueError(label+' row-order numerical compatibility failed')
    return dict(same_order_same_cold_exact=True,same_order_fresh_cold_exact=True,row_reorder_maxabs=error,row_reorder_atol=tolerance,row_reorder_criterion='32float32eps * max(1,fit_Time_scale,prediction_abs,parent_abs); separate compatibility, not bitwise')

def actual_arm(arm):
    g=gate()
    if free()<5.9:raise MemoryError('Preimport reserve5.9GiB')
    import psutil,numpy as np
    busy=psutil.cpu_percent(interval=.4)/100*(os.cpu_count() or 1)
    if busy+1>min(20,(os.cpu_count() or 1)-2):raise RuntimeError('Resource deferred; no training started')
    m=load(H/'main.py','_actual_aggregation_adapter');worker=load(R/'worker_template.py','_original_worker')
    directory=H/'PRIVATE'/arm;directory.mkdir(parents=True,exist_ok=True)
    if (directory/'START.json').exists():raise ValueError('No fit retry')
    process=psutil.Process();start=time.monotonic();minimum=free()
    with (directory/'START.json').open('x',encoding='utf-8') as f:json.dump(dict(pid=os.getpid(),create_time=process.create_time(),executable=sys.executable,command=sys.argv,arm=arm,source_sha256=sha(P/'source.py'),helper_sha256=sha(__file__)),f)
    def callback():
        nonlocal minimum
        minimum=min(minimum,free())
        if minimum<5:raise MemoryError('Runtime reserve5GiB')
        if (R/'STOP').exists() or (H/'STOP').exists():raise RuntimeError('Owned STOP')
    with np.load(R/'data/dataset.npz',allow_pickle=False) as z:x=z['X'].astype(float);names=z['names'].tolist()
    with np.load(R/'data/parents_w07/dev0/predictions.npz',allow_pickle=False) as z:
        indices={k:z[k].astype(int) for k in ('selection_train_idx','selection_valid_idx','train_idx','valid_idx')}
        parents={k:z[k].copy() for k in ('selection_train_oof','selection_valid_pred','train_oof','valid_pred')}
    a,b,tr,va=[indices[k] for k in ('selection_train_idx','selection_valid_idx','train_idx','valid_idx')]
    if any(len(np.unique(v))!=len(v) or (v<0).any() or (v>=len(x)).any() for v in indices.values()) or np.intersect1d(a,b).size or np.intersect1d(tr,va).size or not np.array_equal(np.sort(np.r_[a,b]),np.sort(tr)):raise ValueError('Partition')
    meta=json.loads((R/'data/parents_w07/dev0/metadata.json').read_text(encoding='utf-8-sig'))
    if meta.get('full_training_weights_used') is not False or meta['parent_recipe_hash']!=g['parent_recipe_hash']:raise ValueError('Parent provenance')
    if g.get('root_verified_fit_parent_row_excluded') is not True or g.get('root_verified_query_parent_excluded') is not True:raise ValueError('Parent indirect-boundary root verification missing')
    decoder=load(R/'service_objective/teacher_adapter.py','_selective_decoder');y=decoder.selective_targets(R/'data/dataset.npz',len(x),tr.tolist())
    if not np.isnan(y[va]).all() or not np.isfinite(y[tr]).all():raise ValueError('Outer target boundary')
    selected,final=worker.learning_calls(m,dict(arm=arm),x,y,parents,names,indices,2026100307,callback=callback)
    # Curves, diagnostics, selected/refit/terminal models and their target-free
    # inputs/expectations precede every cold assertion, preserving failed evidence.
    write(directory/'CURVES.json',dict(selection=selected['curves'],refit=final['curves']))
    write(directory/'DIAGNOSTICS.json',dict(selection=selected['diagnostics'],refit=final['diagnostics'],selected_settings=selected['selected_settings']))
    entries=[('selected',selected['model'],x[b],parents['selection_valid_pred']),('selection_terminal',selected['terminal_model'],x[b],parents['selection_valid_pred']),('refit',final['model'],x[va],parents['valid_pred']),('refit_terminal',final['terminal_model'],x[va],parents['valid_pred'])]
    for label,model,q,pa in entries:
        model.save(directory/(label+'.pt'));np.savez(directory/(label+'_INPUT.npz'),X=q,parent=pa);np.save(directory/(label+'_EXPECTED.npy'),model.predict(q,pa))
    evidence={label:persist_and_cold(m,directory,label,model,q,pa) for label,model,q,pa in entries}
    count=sum(v['diagnostics']['actual_passes'] for v in (selected,final));steps=sum(v['diagnostics']['optimizer_updates'] for v in (selected,final))
    if count>360 or steps>11520:raise ValueError('Arm hard budget')
    if selected['curves'][0]['selection_time_mae_min']!=float(np.abs(parents['selection_valid_pred'][:,1]-y[b,1]).mean()):raise ValueError('Epoch0 parent')
    if not np.array_equal(final['prediction'][:,0],parents['valid_pred'][:,0]):raise ValueError('Iron changed')
    for result,fit in ((selected,a),(final,tr)):
        if result['model'].prep.fingerprint()!=m.Prep(x[fit],names).fingerprint() or result['diagnostics']['memory_rows']!=len(fit):raise ValueError('Own-fit reconstruction')
    gate();write(directory/'REPORT.json',dict(status='COMPLETE_INTERNAL_PAIR_ARM_LOCAL_ONLY',arm=arm,actual_passes=count,optimizer_updates=steps,minimum_free_gib=minimum,seconds=time.monotonic()-start,peak_rss_gib=getattr(process.memory_info(),'peak_wset',process.memory_info().rss)/2**30,cold=evidence,outer_labels_decoded=False,outer_scored=False,convergence_proved=False,selected_settings=selected['selected_settings'],initial_parameter_sha256=selected['diagnostics']['initial_parameter_sha256'],permutation_hashes=selected['diagnostics']['permutation_hashes']))
    write(directory/'MANIFEST.json',{p.name:sha(p) for p in directory.iterdir() if p.is_file() and p.name!='MANIFEST.json'})

def main():
    if len(sys.argv)==4 and sys.argv[1]=='--cold':
        gate()
        if free()<5.9:raise MemoryError('Cold preimport reserve5.9GiB')
        m=load(H/'main.py','_cold_adapter');import numpy as np
        directory=pathlib.Path(sys.argv[2]).resolve();label=sys.argv[3]
        if not directory.is_relative_to((H/'PRIVATE').resolve()) or label not in ('selected','selection_terminal','refit','refit_terminal'):raise ValueError('Cold scope')
        with np.load(directory/(label+'_INPUT.npz'),allow_pickle=False) as z:
            if set(z.files)!={'X','parent'}:raise ValueError('Cold target-free')
            np.save(directory/(label+'_FRESH.npy'),m.Model.load(directory/(label+'.pt')).predict(z['X'],z['parent']))
        gate();return
    if len(sys.argv)==3 and sys.argv[1]=='--arm' and sys.argv[2] in ('decode_then_pool','pool_then_decode'):actual_arm(sys.argv[2]);return
    if len(sys.argv)==2 and sys.argv[1]=='--pair':
        gate()
        if (H/'PAIR_START.json').exists():raise ValueError('No implicit pair retry')
        if free()<5.9:raise MemoryError('Pair preimport reserve5.9GiB')
        with (H/'PAIR_START.json').open('x',encoding='utf-8') as f:json.dump(dict(pid=os.getpid(),command=sys.argv,helper_sha256=sha(__file__)),f)
        for arm in ('decode_then_pool','pool_then_decode'):
            subprocess.run([sys.executable,'-X','utf8','-B',str(H/'run.py'),'--arm',arm],check=True)
        reports=[json.loads((H/'PRIVATE'/arm/'REPORT.json').read_text(encoding='utf-8')) for arm in ('decode_then_pool','pool_then_decode')]
        if sum(v['actual_passes'] for v in reports)>720 or sum(v['optimizer_updates'] for v in reports)>23040:raise ValueError('Pair budget')
        if reports[0]['initial_parameter_sha256']!=reports[1]['initial_parameter_sha256']:raise ValueError('Common init')
        n=min(len(v['permutation_hashes']) for v in reports)
        if reports[0]['permutation_hashes'][:n]!=reports[1]['permutation_hashes'][:n]:raise ValueError('Common prefix permutations')
        gate();write(H/'PAIR_REPORT.json',dict(status='COMPLETE_PAIRED_INTERNAL_ENGINEERING',arms=reports,outer_scored=False,new_official_gain_established=False));return
    raise ValueError('Explicit --arm requires root gate; no implicit launch or worker.run')
if __name__=='__main__':main()
