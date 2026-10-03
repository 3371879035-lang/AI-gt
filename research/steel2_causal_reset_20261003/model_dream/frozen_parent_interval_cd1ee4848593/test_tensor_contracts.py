"""Optional synthetic-only numerical gate; no real data/checkpoints. No waits."""
import os,ctypes,pathlib,importlib.util,json,hashlib,tempfile
H=pathlib.Path(__file__).resolve().parent
class S(ctypes.Structure):
    _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(k,ctypes.c_ulonglong) for k in ('total','avail','page','availpage','virt','availvirt','extended')]
v=S();v.length=ctypes.sizeof(v);ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(v));initial=v.avail/2**30
if initial<5.9:raise MemoryError('Preimport5.9GiB; defer without waiting')
spec=importlib.util.spec_from_file_location('_parent_interval',H/'main.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
import numpy as np,torch
minimum=initial
def guard():
    global minimum
    minimum=min(minimum,m.free())
    if minimum<5:raise MemoryError('Reserve5GiB')
rng=np.random.default_rng(234);x=rng.normal(size=(97,4));x[:,3]=np.arange(97)%2;names=['a','b','c','spout_no'];y=np.c_[100+abs(x[:,0]),20+3*np.sin(x[:,0])+x[:,1]**2];parent=np.c_[y[:,0],y[:,1]+.8*x[:,2]+.3]
def fit(arm,epochs):return m.fit_predict({'arm':arm},x,y,parent,x[:19],parent[:19],names,61,selected_settings={**m.FIXED,'arm':arm,'epochs':epochs},callback=guard)
a=fit('nominal',4);b=fit('interval',4);assert a['diagnostics']['optimizer_updates']==b['diagnostics']['optimizer_updates']==4
assert all(r['fit_interval_worst_mae_min']>=r['fit_time_mae_min']-1e-10 for r in b['curves'][1:]);assert b['curves'][-1]['head_motion']>0 and b['curves'][-1]['body_motion']>0
zero=fit('interval',0);assert zero['learned_model'] is None and np.array_equal(zero['prediction'],parent[:19])
torch.manual_seed(61);net=m.Net(m.Prep(x,names).transform(x).shape[1]);cold=m.Model({**m.FIXED,'arm':'nominal'},m.Prep(x,names),20.,2.,net);assert np.array_equal(cold.predict(x,parent),parent)
d=torch.tensor([.3,-2.],dtype=torch.float64,requires_grad=True);off=torch.tensor([.1,0.],dtype=torch.float64);p=torch.tensor([80.,2.],dtype=torch.float64);truth=torch.tensor([40.,5.],dtype=torch.float64);loss=m.physical_errors(d,off,p,truth,100.,10.)[1].sum();g=torch.autograd.grad(loss,d)[0];eps=1e-6;fd=(m.physical_errors(d.detach()+eps,off,p,truth,100.,10.)[1]-m.physical_errors(d.detach()-eps,off,p,truth,100.,10.)[1])/(2*eps);assert float((g-fd).abs().max())<1e-6
with tempfile.TemporaryDirectory(dir=H) as tmp:
    path=pathlib.Path(tmp)/'synthetic.pt';b['model'].save(path);assert np.array_equal(m.Model.load(path).predict(x[:19],parent[:19]),b['prediction'])
assert np.array_equal(b['prediction'][:,0],parent[:19,0]);whole=b['model'].predict(x,parent);batch=np.vstack([b['model'].predict(q,p) for q,p in zip(np.array_split(x,3),np.array_split(parent,3))]);assert np.max(abs(whole-batch))<1e-10
for ep in (1.2,True):
    try:fit_config={**m.FIXED,'arm':'interval','epochs':ep};m.fit_predict({'arm':'interval'},x,y,parent,x[:19],parent[:19],names,61,selected_settings=fit_config,callback=guard)
    except ValueError:pass
    else:raise AssertionError('No silent epoch truncation')
sel_y=parent[:19].copy()
sel=m.fit_predict({'arm':'interval'},x,y,parent,x[:19],parent[:19],names,61,selection_y=sel_y,callback=guard)
assert sel['selected_settings']['epochs']==0 and len(sel['curves'])==33 and sel['diagnostics']['actual_passes']==32
ref=m.fit_predict({'arm':'interval'},x,y,parent,x[:19],parent[:19],names,61,selected_settings=sel['selected_settings'],callback=guard);assert ref['diagnostics']['optimizer_updates']==0 and ref['terminal_model'].net is None
assert a['diagnostics']['initial_parameter_sha256']==b['diagnostics']['initial_parameter_sha256'] and a['diagnostics']['permutation_hashes']==b['diagnostics']['permutation_hashes']
report=dict(status='SYNTHETIC_TENSOR_ONLY_PASS',source_sha256=hashlib.sha256((H/'main.py').read_bytes()).hexdigest(),initial_available_gib=initial,minimum_available_gib=minimum,native_threads=torch.get_num_threads(),fit_updates_per_ownrefit_arm=4,selection_patience_stop_epochs=32,selection_to_zero_ownrefit_pass=True,integral_epoch_rejections=True,paired_initial_parameter_and_shuffle_identity=True,exact_identity=True,parent_Iron_exact=True,positive_worst_risk_dominates=True,same_cold_exact=True,FD_max_error=float((g-fd).abs().max()),official_data_loaded=False,scope='Synthetic ownrefit2x4updates plus one32epoch selection-to-ownrefit0 path. Actual official selection/fullcap and fresh child deferred to approved helper.')
(H/'SYNTHETIC_REPORT.json').write_text(json.dumps(report,indent=2)+'\n','utf-8');print(json.dumps(report,indent=2))
