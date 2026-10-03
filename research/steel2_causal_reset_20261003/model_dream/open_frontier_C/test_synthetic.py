"""Bounded generated fixture only; no official data or teacher model access."""
import sys,os,json,hashlib,importlib.util,pathlib,subprocess
sys.dont_write_bytecode=True
import physical_curvature as m
HERE=pathlib.Path(__file__).resolve().parent;np=m.np;torch=m.torch
if len(sys.argv)>1:
    arm=sys.argv[1];model=m.Model.load(HERE/(arm+'_synthetic.pt'))
    np.save(HERE/(arm+'_fresh.npy'),model.predict(np.load(HERE/'query.npy'),np.load(HERE/'parent.npy')));raise SystemExit
def main():
    checks={};rng=np.random.default_rng(13);names=['f'+str(i) for i in range(21)]+['spout_no']
    x=rng.normal(size=(48,22));x[:,-1]=np.arange(48)%2
    parent=np.tile([30.,100.],(48,1));y=parent.copy();y[:,1]=100+8*np.sin(x[:,0])+3*x[:,1]
    prep=m.Prep(x[:40],names);z,cat=prep.transform(x[:40]);state=json.dumps(prep.__dict__,default=lambda v:v.tolist(),sort_keys=True)
    prep.transform(x[40:]*100);checks['query_prep_frozen']=state==json.dumps(prep.__dict__,default=lambda v:v.tolist(),sort_keys=True)
    torch.manual_seed(9);a=m.Net(21,3,{**m.DEFAULTS,'arm':'curvature'}).double()
    torch.manual_seed(9);b=m.Net(21,3,{**m.DEFAULTS,'arm':'risk_only'}).double()
    checks['initial_all_parameters_identical']=all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items())
    tx=torch.from_numpy(z[:3]).double().requires_grad_(True);tc=torch.from_numpy(cat[:3]).double();v=torch.tensor(rng.choice([-1.,1.],size=tx.shape),dtype=torch.float64)
    checks['initial_forward_identical']=torch.equal(a(tx,tc),b(tx,tc))
    with torch.no_grad():a.head.weight.fill_(.13)
    first=torch.autograd.grad(a(tx,tc).sum(),tx,create_graph=True)[0];hv=torch.autograd.grad((first*v).sum(),tx,create_graph=True)[0]
    eps=1e-5
    def input_grad(xx):
        xx=xx.detach().requires_grad_(True);return torch.autograd.grad(a(xx,tc).sum(),xx)[0]
    fd=(input_grad(tx+eps*v)-input_grad(tx-eps*v))/(2*eps)
    checks['exact_HVP_directional_gradient_FD']=torch.allclose(hv,fd,atol=1e-8,rtol=1e-5)
    energy=m.curvature_energy(a,tx,tc,v);param=a.head.weight;grad=torch.autograd.grad(energy,param)[0];value=float(param[0,0].detach())
    with torch.no_grad():param[0,0]=value+eps
    plus=m.curvature_energy(a,tx,tc,v).detach()
    with torch.no_grad():param[0,0]=value-eps
    minus=m.curvature_energy(a,tx,tc,v).detach()
    with torch.no_grad():param[0,0]=value
    checks['third_mixed_derivative_parameter_FD']=abs(float((plus-minus)/(2*eps)-grad[0,0]))<1e-8
    checks['penalty_reachable_nonzero']=float(energy.detach())>0 and float(grad.norm())>0
    # Enumerating orthogonal sign probes equals the full Hessian Frobenius norm.
    small=torch.tensor([[.3,-.7]],dtype=torch.float64,requires_grad=True);dummy=torch.zeros((1,1),dtype=torch.float64)
    class Quadratic:
        def __call__(self,q,c):return 2*q[:,0]**2+q[:,0]*q[:,1]+3*q[:,1]**2
    energies=[m.curvature_energy(Quadratic(),small,dummy,torch.tensor([p],dtype=torch.float64)) for p in ([1.,1.],[1.,-1.])]
    checks['Hutchinson_exact_quadratic_identity']=abs(float(torch.stack(energies).mean())-27.)<1e-12
    np.save(HERE/'query.npy',x[40:]);np.save(HERE/'parent.npy',parent[40:])
    for arm in ('risk_only','curvature'):
        res=m.fit_predict(dict(arm=arm),x[:40],y[:40],parent[:40],x[40:],parent[40:],names,9,selected_settings={**m.DEFAULTS,'arm':arm,'epochs':2})
        checks[arm+'_exact_refit_epochs']=len(res['curves'])==3
        checks[arm+'_positive_finite']=bool(np.isfinite(res['prediction']).all() and (res['prediction']>0).all())
        checks[arm+'_Iron_bitwise_parent']=np.array_equal(res['prediction'][:,0],parent[40:,0])
        changed=parent[40:].copy();changed[:,1]=np.nan
        checks[arm+'_parent_Time_unused']=np.array_equal(res['prediction'],res['model'].predict(x[40:],changed))
        res['model'].save(HERE/(arm+'_synthetic.pt'))
        checks[arm+'_same_cold_bitwise']=np.array_equal(res['prediction'],m.Model.load(HERE/(arm+'_synthetic.pt')).predict(x[40:],parent[40:]))
        if m.available_gib()<5.9:raise MemoryError('Fresh synthetic cold gate')
        cp=subprocess.run([sys.executable,'-X','utf8','-B',str(__file__),arm],capture_output=True,text=True)
        checks[arm+'_fresh_cold_bitwise']=cp.returncode==0 and np.array_equal(res['prediction'],np.load(HERE/(arm+'_fresh.npy')))
    wp=HERE.parents[1]/'worker_template.py'
    assert hashlib.sha256(wp.read_bytes()).hexdigest()=='b59f109a5a4bbf8d947f1f24ed8f9ced4b77912bb5bf897802e7783ef14faa51'
    spec=importlib.util.spec_from_file_location('_original_worker',wp);worker=importlib.util.module_from_spec(spec);spec.loader.exec_module(worker)
    indices=dict(selection_train_idx=np.arange(32),selection_valid_idx=np.arange(32,40),train_idx=np.arange(40),valid_idx=np.arange(40,48))
    parents={k:parent[v].copy() for k,v in [('selection_train_oof',indices['selection_train_idx']),('selection_valid_pred',indices['selection_valid_idx']),('train_oof',indices['train_idx']),('valid_pred',indices['valid_idx'])]}
    scoped=y.copy();scoped[40:]=np.nan
    selected,final=worker.learning_calls(m,dict(arm='curvature'),x,scoped,parents,names,indices,9,callback=m.guard)
    checks['original_worker_selection_ownrefit_outerNaN']=np.isnan(scoped[40:]).all() and final['diagnostics']['fit_rows']==40 and len(final['curves'])==selected['selected_settings']['epochs']+1
    for label,kwargs in [('boolean_seed',dict(seed=True)),('fractional_epoch',dict(selected_settings={**m.DEFAULTS,'epochs':.5})),('changed_recipe',dict(config={'width':64}))]:
        args=dict(config={},x=x[:40],y=y[:40],parent=parent[:40],query_x=x[40:],query_parent=parent[40:],names=names,seed=9,selected_settings={**m.DEFAULTS,'epochs':0});args.update(kwargs)
        try:m.fit_predict(**args);checks[label+'_rejected']=False
        except (ValueError,TypeError):checks[label+'_rejected']=True
    report=dict(status='PASS' if all(checks.values()) else 'FAIL',checks=checks,contracts=len(checks),fixture_only=True,official_data_loaded=False,original_worker_generated_fixture=True,actual_training_authorized=False,module_sha256=hashlib.sha256((HERE/'physical_curvature.py').read_bytes()).hexdigest())
    (HERE/'SYNTHETIC_CONTRACT_RESULTS.json').write_text(json.dumps(report,indent=2)+'\n','utf-8');print(json.dumps(report));assert all(checks.values())
if __name__=='__main__':main()
