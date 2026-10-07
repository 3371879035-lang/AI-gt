"""Generated data only; original worker API and independent target-free cold."""
import os,sys,pathlib,json,hashlib,importlib.util,subprocess
sys.dont_write_bytecode=True
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
H=pathlib.Path(__file__).resolve().parent;R=H.parent.parents[1]
def load(p,name):
    s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
m=load(H/'main.py','_synthetic_adapter')
import numpy as np,torch
torch.set_num_threads(1)
if len(sys.argv)==3 and sys.argv[1]=='--cold':
    p=pathlib.Path(sys.argv[2]).resolve()
    if not p.is_relative_to((H/'SYNTHETIC_PRIVATE').resolve()):raise ValueError('Synthetic path')
    with np.load(p/'INPUT.npz',allow_pickle=False) as z:
        if set(z.files)!={'X','parent'}:raise ValueError('Target-free cold')
        np.save(p/'FRESH.npy',m.Model.load(p/'model.pt').predict(z['X'],z['parent']))
    sys.exit(0)
passed=[]
def check(n,c):
    if not bool(c):raise AssertionError(n)
    passed.append(n)
worker=load(R/'worker_template.py','_worker_learning_api_only')
rng=np.random.default_rng(4801);x=rng.normal(size=(48,22));x[:,21]=rng.integers(0,3,48);x[0,0]=np.nan
names=['field_'+str(i) for i in range(21)]+['spout_no']
y=np.c_[100+2*np.nan_to_num(x[:,0]),25+2*x[:,1]+x[:,2]**2]
indices=dict(selection_train_idx=np.arange(32),selection_valid_idx=np.arange(32,40),train_idx=np.arange(40),valid_idx=np.arange(40,48))
parents={k:np.c_[np.full(n,100.),np.full(n,25.)] for k,n in [('selection_train_oof',32),('selection_valid_pred',8),('train_oof',40),('valid_pred',8)]}
labels=y.copy();labels[40:]=np.nan
calls=[]
class Spy:
    @staticmethod
    def fit_predict(config,fx,fy,pa,qx,qp,names,seed,**kw):
        calls.append(dict(fit_rows=len(fx),fit_targets_finite=bool(np.isfinite(fy).all()),query_rows=len(qx),has_selection='selection_y'in kw,has_settings='selected_settings'in kw))
        return dict(selected_settings=dict(epochs=0))
worker.learning_calls(Spy,{},x,labels,parents,names,indices,2026100307)
check('original_worker_A_then_TR_boundary',calls==[dict(fit_rows=32,fit_targets_finite=True,query_rows=8,has_selection=True,has_settings=False),dict(fit_rows=40,fit_targets_finite=True,query_rows=8,has_selection=False,has_settings=True)])
check('outer_labels_remain_NaN',np.isnan(labels[40:]).all())
prep=m.Prep(x[:32],names);z=prep.transform(x)
check('encoding_dimension_and_finite',z.shape==(48,109) and np.isfinite(z).all())
check('nominal_unknown_channel',m.Prep(x[:32],names).transform(np.c_[x[32:33,:21],[[999.]]])[:,-1].item()==1)
check('fit_prep_query_transform_immutable',prep.fingerprint()==m.Prep(x[:32],names).fingerprint())
out={};base=H/'SYNTHETIC_PRIVATE';base.mkdir(exist_ok=True)
for arm in ('decode_then_pool','pool_then_decode'):
    selected,final=worker.learning_calls(m,dict(arm=arm),x,labels,parents,names,indices,2026100307)
    directory=base/arm;directory.mkdir(exist_ok=True)
    (directory/'CURVES.json').write_text(json.dumps(dict(selection=selected['curves'],refit=final['curves']),indent=2),encoding='utf-8')
    (directory/'DIAGNOSTICS.json').write_text(json.dumps(dict(selection=selected['diagnostics'],refit=final['diagnostics']),indent=2),encoding='utf-8')
    entries=[('selected',selected['model'],x[32:40],parents['selection_valid_pred']),('terminal',selected['terminal_model'],x[32:40],parents['selection_valid_pred']),('refit',final['model'],x[40:],parents['valid_pred']),('refit_terminal',final['terminal_model'],x[40:],parents['valid_pred'])]
    # Persist every state/input/expectation before asserting cold equality.
    for label,model,q,parent in entries:
        p=directory/label;p.mkdir(exist_ok=True);model.save(p/'model.pt');np.savez(p/'INPUT.npz',X=q,parent=parent);np.save(p/'EXPECTED.npy',model.predict(q,parent))
    for label,model,q,parent in entries:
        p=directory/label;expected=np.load(p/'EXPECTED.npy',allow_pickle=False);same=m.Model.load(p/'model.pt').predict(q,parent);np.save(p/'SAME.npy',same)
        subprocess.run([sys.executable,'-X','utf8','-B',str(__file__),'--cold',str(p)],check=True)
        check(arm+'_'+label+'_same_order_same_cold_exact',np.array_equal(same,expected))
        check(arm+'_'+label+'_same_order_fresh_cold_exact',np.array_equal(np.load(p/'FRESH.npy',allow_pickle=False),expected))
        permutation=np.arange(len(q))[::-1];reorder=model.predict(q[permutation],parent[permutation])[np.argsort(permutation)]
        tolerance=32*np.finfo(np.float32).eps*max(1.,model.scale,float(np.abs(parent).max()),float(np.abs(expected).max()))
        check(arm+'_'+label+'_roworder_compatibility',np.abs(reorder-expected).max()<=tolerance)
        check(arm+'_'+label+'_Iron_exact',np.array_equal(expected[:,0],parent[:,0]))
    check(arm+'_epoch0parent',selected['curves'][0]['selection_time_mae_min']==float(np.abs(parents['selection_valid_pred'][:,1]-y[32:40,1]).mean()))
    check(arm+'_fit_only_prep_and_support_ownrefit',final['model'].prep.fingerprint()==m.Prep(x[:40],names).fingerprint() and final['diagnostics']['memory_rows']==40)
    check(arm+'_true_pass_and_step_accounting',all(v['diagnostics']['optimizer_updates']==v['diagnostics']['actual_passes'] for v in (selected,final)))
    check(arm+'_hard_budget',sum(v['diagnostics']['actual_passes'] for v in (selected,final))<=360 and sum(v['diagnostics']['optimizer_updates'] for v in (selected,final))<=11520)
    check(arm+'_terminal_retained',selected['terminal_model'].epoch==selected['diagnostics']['actual_passes'])
    check(arm+'_positive_finite_serving',np.isfinite(final['prediction']).all() and (final['prediction']>0).all())
    check(arm+'_normalizer_exact_fit_labels',selected['model'].center==float(np.median(y[:32,1])) and selected['model'].scale==float(y[:32,1].std()))
    out[arm]=dict(initial=selected['diagnostics']['initial_parameter_sha256'],orders=selected['diagnostics']['permutation_hashes'],passes=selected['diagnostics']['actual_passes'])
check('matched_initial_parameters',out['decode_then_pool']['initial']==out['pool_then_decode']['initial'])
n=min(len(out['decode_then_pool']['orders']),len(out['pool_then_decode']['orders']))
check('matched_common_prefix_permutations',out['decode_then_pool']['orders'][:n]==out['pool_then_decode']['orders'][:n])
fixed={**m.DEFAULTS,'arm':'pool_then_decode','epochs':1}
one=m.fit_predict(dict(arm='pool_then_decode'),x[:32],y[:32],parents['selection_train_oof'],x[32:40],parents['selection_valid_pred'],names,2026100307,selected_settings=fixed)
altered=m.fit_predict(dict(arm='pool_then_decode'),x[:32],y[:32],parents['selection_train_oof'],x[32:40]*2,parents['selection_valid_pred'],names,2026100307,selected_settings=fixed)
check('fixed_refit_query_X_not_learning',m.digest(one['model'].net)==m.digest(altered['model'].net))
check('onepass_capexhausted_no_convergence',one['diagnostics']['actual_passes']==1 and one['diagnostics']['cap_exhausted'] and not one['diagnostics']['convergence_proved'])
try:m.fit_predict({},x[:32],y[:32],parents['selection_train_oof'],x[32:40],parents['selection_valid_pred'],names,2026100307);rejected=False
except ValueError:rejected=True
check('selection_refit_XOR',rejected)
run=load(H/'run.py','_gate_source_only')
try:run.gate();rejected=False
except ValueError:rejected=True
check('official_helper_without_root_gate_rejected',rejected)
report=dict(status='GENERATED_SYNTHETIC_ADAPTER_ENGINEERING_PASSED',count=len(passed),contracts=passed,generated_only=True,official_data_decodes=0,official_checkpoint_loads=0,actual_official_fits=0,synthetic_training_calls=6,source_sha256=hashlib.sha256((H/'main.py').read_bytes()).hexdigest(),graph_sha256=m.GRAPH_SHA,worker_sha256=hashlib.sha256((R/'worker_template.py').read_bytes()).hexdigest(),arms=out,roworder_scope='Independent32float32eps scaled absolute compatibility; same-order cold remains exact',no_scientific_gain_claim=True)
(H/'SYNTHETIC_REPORT.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(dict(status=report['status'],count=len(passed),actual_official_fits=0)))
