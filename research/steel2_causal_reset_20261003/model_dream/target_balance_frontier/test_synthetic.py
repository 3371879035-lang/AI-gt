"""Generated fixture only; no official labels/model reads."""
import sys,json,hashlib,pathlib,subprocess,importlib.util
sys.dont_write_bytecode=True
import cross_target_exchange as m
HERE=pathlib.Path(__file__).resolve().parent;np=m.np;torch=m.torch
if len(sys.argv)>1:
    arm=sys.argv[1];model=m.Model.load(HERE/(arm+'_fixture.pt'))
    np.save(HERE/(arm+'_fresh.npy'),model.predict(np.load(HERE/'query.npy'),np.load(HERE/'parent.npy')));raise SystemExit
def main():
    checks={};rng=np.random.default_rng(41);names=['f'+str(i) for i in range(21)]+['spout_no']
    x=rng.normal(size=(48,22));x[:,-1]=np.arange(48)%2
    y=np.column_stack((500+20*np.sin(x[:,0])+10*x[:,1],100+7*np.sin(x[:,0])+4*x[:,2]));parent=np.tile([510.,105.],(48,1))
    prep=m.Prep(x[:40],names);z,cat=prep.transform(x[:40]);frozen=json.dumps(prep.__dict__,default=lambda v:v.tolist(),sort_keys=True)
    prep.transform(x[40:]*100);checks['query_does_not_refit_prep']=frozen==json.dumps(prep.__dict__,default=lambda v:v.tolist(),sort_keys=True)
    torch.manual_seed(7);a=m.Net(21,3,{**m.DEFAULTS,'arm':'exchange'}).double()
    torch.manual_seed(7);b=m.Net(21,3,{**m.DEFAULTS,'arm':'private'}).double()
    tx=torch.from_numpy(z[:4]).double();tc=torch.from_numpy(cat[:4]).double()
    checks['all_parameters_initial_bitwise_match']=all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items())
    checks['initial_encoded_feature_RMS_match']=torch.equal(a.encode(tx,tc),b.encode(tx,tc))
    checks['initial_forward_match']=torch.equal(a(tx,tc),b(tx,tc))
    checks['initial_exchange_identity']=torch.equal(a.matrices(),a.identity[None,None].expand_as(a.raw_exchange))
    with torch.no_grad():
        for net in (a,b):
            for head in net.heads:head.weight.fill_(.1)
            net.raw_exchange[:,:,0,1]=.2;net.raw_exchange[:,:,1,0]=-.1
    checks['control_offdiagonal_exact_zero']=bool((b.matrices()[:,:,0,1]==0).all() and (b.matrices()[:,:,1,0]==0).all())
    checks['treatment_changes_function']=not torch.equal(a(tx,tc),b(tx,tc))
    iron=a(tx,tc)[:,0].sum();ga=torch.autograd.grad(iron,a.first[1].weight)[0]
    gb=torch.autograd.grad(b(tx,tc)[:,0].sum(),b.first[1].weight)[0]
    checks['Iron_has_Time_stream_gradient_exchange']=float(ga.norm())>1e-8
    checks['private_Iron_Time_stream_gradient_zero']=bool((gb==0).all())
    gt=torch.autograd.grad(a(tx,tc)[:,1].sum(),a.first[0].weight)[0]
    checks['Time_has_Iron_stream_gradient_exchange']=float(gt.norm())>1e-8
    param=a.raw_exchange;grad=torch.autograd.grad(a(tx,tc).sum(),param)[0];eps=1e-5;index=(0,0,0,1);value=float(param[index].detach())
    with torch.no_grad():param[index]=value+eps
    plus=a(tx,tc).sum().detach()
    with torch.no_grad():param[index]=value-eps
    minus=a(tx,tc).sum().detach()
    with torch.no_grad():param[index]=value
    checks['exchange_parameter_FD']=abs(float((plus-minus)/(2*eps)-grad[index]))<1e-8
    pred=y+np.array([3.,2.]);mm=m.physical_metrics(y,pred)
    checks['physical_risk_matches_official_score']=abs(mm['score']-(100-50*np.abs(y-pred).sum(0).__truediv__(y.sum(0)).sum()))<1e-12
    scaled=m.physical_metrics(y*np.array([1000.,60.]),pred*np.array([1000.,60.]))
    checks['joint_risk_invariant_target_unit_scaling']=abs(mm['wmape_sum']-scaled['wmape_sum'])<1e-12
    np.save(HERE/'query.npy',x[40:]);np.save(HERE/'parent.npy',parent[40:])
    for arm in ('private','exchange'):
        r=m.fit_predict(dict(arm=arm),x[:40],y[:40],parent[:40],x[40:],parent[40:],names,7,selected_settings={**m.DEFAULTS,'arm':arm,'epochs':2})
        checks[arm+'_ownfit_target_medians']=np.array_equal(r['model'].scale,np.median(y[:40],0))
        checks[arm+'_exact_refit_epochs']=len(r['curves'])==3
        checks[arm+'_positive_finite_both']=bool(np.isfinite(r['prediction']).all() and (r['prediction']>0).all())
        checks[arm+'_both_parents_unused']=np.array_equal(r['prediction'],r['model'].predict(x[40:],np.full((8,2),np.nan)))
        r['model'].save(HERE/(arm+'_fixture.pt'))
        checks[arm+'_same_cold_bitwise']=np.array_equal(r['prediction'],m.Model.load(HERE/(arm+'_fixture.pt')).predict(x[40:],parent[40:]))
        if m.available_gib()<5.9:raise MemoryError('Fresh synthetic cold admission')
        cp=subprocess.run([sys.executable,'-X','utf8','-B',str(__file__),arm],capture_output=True,text=True)
        checks[arm+'_fresh_cold_bitwise']=cp.returncode==0 and np.array_equal(r['prediction'],np.load(HERE/(arm+'_fresh.npy')))
    wp=HERE.parents[1]/'worker_template.py';assert hashlib.sha256(wp.read_bytes()).hexdigest()=='b59f109a5a4bbf8d947f1f24ed8f9ced4b77912bb5bf897802e7783ef14faa51'
    sp=importlib.util.spec_from_file_location('_original_worker',wp);worker=importlib.util.module_from_spec(sp);sp.loader.exec_module(worker)
    indices=dict(selection_train_idx=np.arange(32),selection_valid_idx=np.arange(32,40),train_idx=np.arange(40),valid_idx=np.arange(40,48))
    parents={k:parent[v].copy() for k,v in [('selection_train_oof',indices['selection_train_idx']),('selection_valid_pred',indices['selection_valid_idx']),('train_oof',indices['train_idx']),('valid_pred',indices['valid_idx'])]}
    scoped=y.copy();scoped[40:]=np.nan
    selected,final=worker.learning_calls(m,dict(arm='exchange'),x,scoped,parents,names,indices,7,callback=m.guard)
    checks['original_worker_both_target_outerNaN']=np.isnan(scoped[40:]).all() and final['diagnostics']['fit_rows']==40 and len(final['curves'])==selected['selected_settings']['epochs']+1
    epoch=selected['selected_settings']['epochs'];chosen=next(v for v in selected['curves'] if v['epoch']==epoch)
    checks['joint_selection_minimum']=abs(chosen['selection_wmape_sum']-min(v['selection_wmape_sum'] for v in selected['curves']))<1e-10
    for label,kwargs in [('boolean_seed',dict(seed=True)),('fractional_epoch',dict(selected_settings={**m.DEFAULTS,'epochs':.5})),('recipe_drift',dict(config={'width':64}))]:
        args=dict(config={},x=x[:40],y=y[:40],parent=parent[:40],query_x=x[40:],query_parent=parent[40:],names=names,seed=7,selected_settings={**m.DEFAULTS,'epochs':0});args.update(kwargs)
        try:m.fit_predict(**args);checks[label+'_rejected']=False
        except (ValueError,TypeError):checks[label+'_rejected']=True
    checks={k:bool(v) for k,v in checks.items()}
    report=dict(status='PASS' if all(checks.values()) else 'FAIL',contracts=len(checks),checks=checks,official_data_loaded=False,fixture_only=True,original_worker_generated_fixture=True,module_sha256=hashlib.sha256((HERE/'cross_target_exchange.py').read_bytes()).hexdigest())
    (HERE/'SYNTHETIC_CONTRACT_RESULTS.json').write_text(json.dumps(report,indent=2)+'\n','utf-8');print(json.dumps(report));assert all(checks.values())
if __name__=='__main__':main()
