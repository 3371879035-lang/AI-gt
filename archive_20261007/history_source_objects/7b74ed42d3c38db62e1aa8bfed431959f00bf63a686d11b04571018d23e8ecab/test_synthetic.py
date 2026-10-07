"""One bounded generated-fixture contract run; no official data/model reads."""
import os,sys
sys.dont_write_bytecode=True
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import json,hashlib,importlib.util,pathlib,subprocess
import bernstein_iron as m
HERE=pathlib.Path(__file__).resolve().parent
np=m.np;torch=m.torch
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
if len(sys.argv)>1:
    arm=sys.argv[1];model=m.Model.load(HERE/(arm+'_synthetic.pt'))
    np.save(HERE/(arm+'_fresh.npy'),model.predict(np.load(HERE/'synthetic_query.npy'),np.load(HERE/'synthetic_parent.npy')));raise SystemExit

def main():
    m.guard();checks={};rng=np.random.default_rng(730)
    x=rng.normal(size=(48,22));x[:,-1]=np.arange(48)%2;names=['f'+str(i) for i in range(21)]+['spout_no']
    parent=np.tile([31.,100.],(48,1));y=parent.copy();y[:,0]=30+3*np.tanh(x[:,0]+.2*x[:,1]);y[:,1]=100
    prep=m.Prep(x[:40],names);z,cat=prep.transform(x[:40]);t=torch.from_numpy(z).double()
    torch.manual_seed(8);a=m.Net(21,3,{**m.DEFAULTS,'arm':'monotone'}).double()
    torch.manual_seed(8);b=m.Net(21,3,{**m.DEFAULTS,'arm':'signed'}).double()
    checks['same_initial_parameter_graph']=all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items())
    checks['initial_channel_bitwise_match']=torch.equal(a.unnormalized(t),b.unnormalized(t))
    ga=torch.autograd.grad(a.unnormalized(t).sum(),a.raw_increment)[0];gb=torch.autograd.grad(b.unnormalized(t).sum(),b.raw_increment)[0]
    checks['initial_increment_jacobian_match']=torch.allclose(ga,gb,atol=1e-12,rtol=1e-12)
    a.normalize_from_fit(t);b.normalize_from_fit(t)
    checks['same_initial_fit_X_normalizer']=torch.equal(a.channel_center,b.channel_center) and torch.equal(a.channel_scale,b.channel_scale)
    u=torch.linspace(.0001,.9999,121,dtype=torch.float64)[:,None].repeat(1,24)
    with torch.no_grad():a.raw_increment.copy_(torch.randn_like(a.raw_increment)*2);b.raw_increment.fill_(-3)
    checks['monotone_ridge_order']=bool((torch.diff(a.channel_at(u),dim=0)>=-1e-12).all())
    checks['signed_control_can_reverse_ridge']=bool((torch.diff(b.channel_at(u),dim=0)<0).all())
    uu=torch.full((2,24),.41,dtype=torch.float64,requires_grad=True);value=a.channel_at(uu).sum();grad=torch.autograd.grad(value,uu)[0];eps=1e-6
    fd=(a.channel_at(uu.detach()+eps).sum()-a.channel_at(uu.detach()-eps).sum())/(2*eps)
    checks['Bernstein_derivative_finite_difference']=abs(float(fd-grad.sum()))<1e-6
    norm=(a.channel_center.clone(),a.channel_scale.clone());a.unnormalized(t*10)
    checks['query_normalizer_frozen']=torch.equal(norm[0],a.channel_center) and torch.equal(norm[1],a.channel_scale)
    state=json.dumps(prep.__dict__,default=lambda v:v.tolist(),sort_keys=True);prep.transform(x[40:]*100)
    checks['query_prep_frozen']=state==json.dumps(prep.__dict__,default=lambda v:v.tolist(),sort_keys=True)
    np.save(HERE/'synthetic_query.npy',x[40:]);np.save(HERE/'synthetic_parent.npy',parent[40:])
    for arm in ('signed','monotone'):
        res=m.fit_predict(dict(arm=arm),x[:40],y[:40],parent[:40],x[40:],parent[40:],names,8,selected_settings={**m.DEFAULTS,'arm':arm,'epochs':2})
        checks[arm+'_fixed_epochs']=len(res['curves'])==3
        checks[arm+'_positive_finite']=bool(np.isfinite(res['prediction']).all() and (res['prediction']>0).all())
        checks[arm+'_Time_exact_parent']=np.array_equal(res['prediction'][:,1],parent[40:,1])
        changed=parent[40:].copy();changed[:,0]=99999
        checks[arm+'_parent_Iron_independent']=np.array_equal(res['prediction'],res['model'].predict(x[40:],changed))
        res['model'].save(HERE/(arm+'_synthetic.pt'))
        checks[arm+'_same_cold_bitwise']=np.array_equal(res['prediction'],m.Model.load(HERE/(arm+'_synthetic.pt')).predict(x[40:],parent[40:]))
        m.guard()
        if m.available_gib()<5.9:raise MemoryError('Fresh child RAM admission')
        cp=subprocess.run([sys.executable,'-X','utf8','-B',str(__file__),arm],capture_output=True,text=True)
        checks[arm+'_fresh_cold_bitwise']=cp.returncode==0 and np.array_equal(res['prediction'],np.load(HERE/(arm+'_fresh.npy')))
    root=HERE.parents[1];wp=root/'worker_template.py'
    if sha(wp)!='b59f109a5a4bbf8d947f1f24ed8f9ced4b77912bb5bf897802e7783ef14faa51':raise ValueError('Worker ABI drift')
    spec=importlib.util.spec_from_file_location('_synthetic_worker',wp);worker=importlib.util.module_from_spec(spec);spec.loader.exec_module(worker)
    indices=dict(selection_train_idx=np.arange(32),selection_valid_idx=np.arange(32,40),train_idx=np.arange(40),valid_idx=np.arange(40,48))
    parents={k:parent[v].copy() for k,v in [('selection_train_oof',indices['selection_train_idx']),('selection_valid_pred',indices['selection_valid_idx']),('train_oof',indices['train_idx']),('valid_pred',indices['valid_idx'])]}
    scoped=y.copy();scoped[40:]=np.nan
    selected,final=worker.learning_calls(m,dict(arm='monotone'),x,scoped,parents,names,indices,8,callback=m.guard)
    checks['original_worker_selection_ownrefit_with_outer_NaN']=np.isnan(scoped[40:]).all() and final['diagnostics']['fit_rows']==40 and len(final['curves'])==selected['selected_settings']['epochs']+1
    altered=m.fit_predict(dict(arm='monotone'),x[:32],y[:32],parent[:32],x[32:40],parent[32:40],names,8,selection_y=y[32:40]+np.array([.4,0.]))
    checks['selection_labels_not_fitted']=all(u['fit_iron_mae_t']==v['fit_iron_mae_t'] for u,v in zip(selected['curves'],altered['curves']))
    checks['own_refit_prep_rebuilt']=selected['model'].prep.center.shape==final['model'].prep.center.shape and not np.array_equal(selected['model'].prep.center,final['model'].prep.center)
    rejected=0
    for settings in ({**m.DEFAULTS,'epochs':2.5},{**m.DEFAULTS,'epochs':True}):
        try:m.fit_predict({},x[:40],y[:40],parent[:40],x[40:],parent[40:],names,8,selected_settings=settings)
        except ValueError:rejected+=1
    checks['strict_integer_frozen_epoch']=rejected==2
    assert all(checks.values()),checks
    report=dict(status='SYNTHETIC_ONLY_PASS',checks=checks,source_sha256=sha(HERE/'bernstein_iron.py'),original_worker_sha256=sha(wp),real_data_loaded=False,real_training_started=False,benefit_established=False)
    (HERE/'SYNTHETIC_REPORT.json').write_text(json.dumps(report,indent=2)+'\n','utf-8');print(json.dumps(dict(status=report['status'],contracts=len(checks),source_sha256=report['source_sha256'])))
if __name__=='__main__':main()
