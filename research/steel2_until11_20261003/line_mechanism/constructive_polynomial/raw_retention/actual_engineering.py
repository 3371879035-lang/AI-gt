"""One root-gated actual learning_calls smoke; outer target values not decoded."""
import os,sys
sys.dont_write_bytecode=True
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import ctypes,hashlib,importlib.util,json,subprocess,time,traceback,zipfile
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):
    p=Path(p).resolve()
    if HERE not in p.parents:raise ValueError('outside owned engineering directory')
    p.write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False)+'\n','utf-8')
def memory():
    class Status(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong),('total',ctypes.c_ulonglong),
          ('available',ctypes.c_ulonglong),('page',ctypes.c_ulonglong),('available_page',ctypes.c_ulonglong),
          ('virtual',ctypes.c_ulonglong),('available_virtual',ctypes.c_ulonglong),('extended',ctypes.c_ulonglong)]
    s=Status();s.length=ctypes.sizeof(s)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)):raise OSError('RAM query')
    return s.available/2**30
def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec);sys.modules[name]=mod;spec.loader.exec_module(mod);return mod

def run():
    gate_path=ROOT/'reviews/POLYNOMIAL_RAW_RETENTION_SOURCE_ROOT_REVIEW.json'
    gate=json.loads(gate_path.read_text('utf-8'))
    if gate['status']!='ROOT_READ_FIXED_SOURCE_SYNTHETIC_APPROVED_ONCE_BOUNDED_ACTUAL':
        raise ValueError('missing actual engineering authorization')
    module_path=HERE/gate['module']
    if sha(module_path)!=gate['module_sha256']:raise ValueError('root-read scientific source changed')
    import psutil
    cores=os.cpu_count() or 1
    used=psutil.cpu_percent(interval=.25)/100*cores
    resources=dict(available_ram_gib=memory(),logical_cores=cores,observed_used_cores=used,
                   reserve_gib=5.,reserve_cores=2.,worker_threads=1)
    save(HERE/'ACTUAL_RESOURCE_GATE.json',resources)
    if resources['available_ram_gib']<5.9 or used>cores-2:
        save(HERE/'ACTUAL_COMPACT.json',dict(status='DEFERRED_RESOURCE',resources=resources));return
    import numpy as np
    module=load_module('root_gated_polynomial',module_path)
    worker_path=ROOT/'worker_template.py'
    if sha(worker_path)!=gate['worker_sha256']:raise ValueError('worker changed')
    worker=load_module('original_bounded_worker',worker_path)
    dataset=ROOT/'data/dataset.npz';parent_path=ROOT/'data/parents_w07/dev0/predictions.npz'
    oldjob=json.loads((ROOT/'jobs/FULL_G0_FrozenW07_dev0.json').read_text('utf-8'))
    for p,k in ((dataset,'dataset_sha256'),(parent_path,'parent_prediction_sha256'),
                (ROOT/'data/protocol.json','protocol_sha256')):
        if sha(p)!=oldjob[k]:raise ValueError('changed dataset/protocol/parent')
    with np.load(parent_path,allow_pickle=False) as a:
        idx={k:a[k].astype(int) for k in ('selection_train_idx','selection_valid_idx','train_idx','valid_idx')}
        parents={k:a[k].copy() for k in ('selection_train_oof','selection_valid_pred','train_oof','valid_pred')}
    a,b,tr,va=(idx[k] for k in ('selection_train_idx','selection_valid_idx','train_idx','valid_idx'))
    if set(tr)&set(va) or set(a)&set(b) or set(np.r_[a,b])!=set(tr):raise ValueError('partition overlap')
    with np.load(dataset,allow_pickle=False) as d:x=d['X'].astype(float);names=d['names'].tolist()
    y=np.full((len(x),2),np.nan)
    with zipfile.ZipFile(dataset) as archive,archive.open('y.npy') as f:
        version=np.lib.format.read_magic(f)
        if version==(1,0):shape,fortran,dtype=np.lib.format.read_array_header_1_0(f)
        elif version==(2,0):shape,fortran,dtype=np.lib.format.read_array_header_2_0(f)
        else:raise ValueError('unsupported y version')
        if shape!=(len(x),2) or dtype.hasobject:raise ValueError('target shape/layout')
        offset=f.tell()
        if fortran:
            for column in range(2):
                for index in sorted(tr.tolist()):
                    f.seek(offset+(column*len(x)+index)*dtype.itemsize)
                    y[index,column]=np.frombuffer(f.read(dtype.itemsize),dtype=dtype,count=1)[0]
        else:
            for index in sorted(tr.tolist()):
                f.seek(offset+index*2*dtype.itemsize)
                y[index]=np.frombuffer(f.read(2*dtype.itemsize),dtype=dtype,count=2)
    if not np.isfinite(y[tr]).all() or not np.isnan(y[va]).all():raise ValueError('target scope')
    tick=time.monotonic();min_ram=[memory()]
    def callback():
        ram=memory();min_ram[0]=min(min_ram[0],ram)
        if ram<5.:raise RuntimeError('reserve below5GiB; defer not alter other AI')
        if time.monotonic()-tick>300:raise TimeoutError('bounded engineering five-minute budget')
    result=dict(status='STARTED',module_sha256=sha(module_path),worker_sha256=sha(worker_path),
        helper_sha256=sha(__file__),dataset_sha256=sha(dataset),parent_prediction_sha256=sha(parent_path),
        root_source_gate_sha256=sha(gate_path),outer_y_decoded=False,outer_y_is_nan=True,
        outer_metrics_computed=False,currentfit_rows=len(tr),selectionfit_rows=len(a),inner_rows=len(b),
        outer_X_rows=len(va),resources=resources,arms={})
    first_layer=None
    for arm in ('flat','composed'):
        t=time.monotonic()
        selected,final=worker.learning_calls(module,dict(arm=arm),x,y,parents,names,idx,261003,callback=callback)
        layers=selected['model'].state['diagnostics']['layers']
        if first_layer is None:first_layer=layers[0]
        elif first_layer!=layers[0]:raise ValueError('first-layer control mismatch')
        if not np.isnan(y[va]).all():raise ValueError('outer target mutated')
        curve=dict(selection=selected['curves'],refit=final['curves'],
            selected_settings=selected['selected_settings'],
            selection_diagnostics=selected.get('diagnostics',{}),refit_diagnostics=final.get('diagnostics',{}),
            outer_labels_used_for_selection=False)
        save(HERE/(arm+'_ACTUAL_CURVES.json'),curve)
        model=final['model'];pred=final['prediction'];path=HERE/(arm+'_ACTUAL_MODEL.json')
        model.save(path);cold=model.__class__.load(path).predict(x[va],parents['valid_pred'])
        if not np.array_equal(cold,pred):raise ValueError('same-process cold mismatch')
        if not np.array_equal(pred[:,0],parents['valid_pred'][:,0]):raise ValueError('Iron parent altered')
        # Local private query arrays are only for fresh-process serialization.
        np.savez(HERE/(arm+'_COLD_INPUT.npz'),X=x[va],parent=parents['valid_pred'],expected=pred)
        code="import importlib.util,numpy as n;from pathlib import Path;s=importlib.util.spec_from_file_location('coldpoly',r'%s');m=importlib.util.module_from_spec(s);s.loader.exec_module(m);d=n.load(r'%s',allow_pickle=False);p=m.Model.load(r'%s').predict(d['X'],d['parent']);assert n.array_equal(p,d['expected']);print('BITWISE_COLD_PASS')"%(module_path,HERE/(arm+'_COLD_INPUT.npz'),path)
        cp=subprocess.run([sys.executable,'-X','utf8','-B','-c',code],capture_output=True,text=True,timeout=60,env=os.environ.copy())
        if cp.returncode or 'BITWISE_COLD_PASS' not in cp.stdout:raise RuntimeError('fresh cold fail: '+cp.stderr)
        def graph_summary(o):
            s=o['model'].state
            return dict(chosen=s['chosen'],saved_nodes=len(s['nodes']),build_rows=s['diagnostics']['build_rows'],
                regularity_rows=s['diagnostics']['regularity_rows'],
                chosen_regularity_MAE=s['diagnostics']['chosen_regular_mae'],
                layers=[{k:l[k] for k in ('layer','candidates','retained','best_regular_mae')} for l in s['diagnostics']['layers']])
        info=dict(seconds=time.monotonic()-t,chosen_settings=selected['selected_settings'],
            selection_graph=graph_summary(selected),refit_graph=graph_summary(final),
            selection_diagnostics=selected.get('diagnostics',{}),refit_diagnostics=final.get('diagnostics',{}),
            inner_Time_MAE=float(np.abs(selected['prediction'][:,1]-y[b,1]).mean()),
            refit_Time_MAE=float(np.abs(final['train_prediction'][:,1]-y[tr,1]).mean()),
            same_process_cold_bitwise=True,fresh_process_cold_bitwise=True,
            model_sha256=sha(path),curve_sha256=sha(HERE/(arm+'_ACTUAL_CURVES.json')),
            Iron_parent_bitwise=True,no_outer_score=True)
        result['arms'][arm]=info
        save(HERE/'ACTUAL_COMPACT.json',result)
    result.update(status='PASS_ACTUAL_WORKER_NOT_FORMAL_FROZEN',seconds=time.monotonic()-tick,min_available_ram_gib=min_ram[0],
                  exact_selection_first_layer_control=True,resource_checks_are_phase_callbacks_not_continuous=True)
    save(HERE/'ACTUAL_COMPACT.json',result)
    print(json.dumps(dict(status=result['status'],seconds=result['seconds'],outer_scored=False)))

if __name__=='__main__':
    try:run()
    except Exception as e:
        save(HERE/'ACTUAL_ERROR.json',dict(status='INVALID_OR_DEFERRED_ENGINEERING',type=type(e).__name__,message=str(e),traceback=traceback.format_exc(),helper_sha256=sha(__file__)))
        raise
