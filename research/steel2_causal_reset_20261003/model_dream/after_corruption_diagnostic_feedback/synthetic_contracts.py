"""Bounded synthetic-only contracts; no official inputs/imports/weights."""
import os,sys,pathlib,importlib.util,json,ast,hashlib,time,subprocess
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
HERE=pathlib.Path(__file__).resolve().parent
def main():
    import psutil
    if psutil.cpu_count(logical=True)*(1-psutil.cpu_percent(interval=.5)/100)<3:raise RuntimeError('Synthetic admission idle>=3')
    spec=importlib.util.spec_from_file_location('_owned_ft',HERE/'main.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    import numpy as np,torch,psutil
    if len(sys.argv)==3 and sys.argv[1]=='--cold':
        arm=sys.argv[2]
        if arm not in ('diagonal','transitions'):raise ValueError('Arm')
        with np.load(HERE/'SYNTHETIC_COLD_INPUT.npz',allow_pickle=False) as z:np.save(HERE/(arm+'_SYNTHETIC_FRESH.npy'),m.Model.load(HERE/(arm+'_SYNTHETIC.pt')).predict(z['X'],z['parent']))
        return
    tick=time.monotonic();passed=[]
    def check(name,condition):
        if not condition:raise AssertionError(name)
        passed.append(name)
    rng=np.random.default_rng(712);x=rng.normal(size=(72,22));x[:,-1]=np.arange(72)%2+1;names=['f'+str(i) for i in range(21)]+['spout_no'];y=np.column_stack((500+2*x[:,0],120+3*x[:,0]+2*x[:,1]*x[:,2]));parent=np.column_stack((np.full(72,501.),np.full(72,119.)))
    prep=m.Prep(x[:52],names);q=prep.transform(x[:52]);pack=prep.packets(x)
    check('partition_unity_numeric_and_category',np.allclose(pack.sum(-1),1,rtol=0,atol=1e-14));check('fit_centered_basis',np.max(abs(q.mean(0)))<1e-14)
    state=json.dumps(prep.state(),sort_keys=True);extreme=x[52:].copy();extreme[:,0]=1e100;extreme[:,1]=np.nan;extreme[:,-1]=7
    check('finite_missing_extreme_query_basis',np.isfinite(prep.transform(extreme)).all());check('query_support_immutable',state==json.dumps(prep.state(),sort_keys=True));check('unknown_nominal_separate',np.all(prep.packets(extreme)[:,21,2]==1))
    beta,origin=m.additive_origin(q,(y[:52,1]-120)/3);check('fixed24_origin_solves',len(origin)==24 and np.isfinite(beta).all())
    torch.manual_seed(123);a=m.Net(beta);torch.manual_seed(123);b=m.Net(beta);tx=torch.from_numpy(q)
    check('initial_state_identical',m.digest(a)==m.digest(b));check('initial_function_exact',torch.equal(a(tx,'diagonal'),b(tx,'transitions')));check('initial_additive_origin_numerical',np.allclose(a(tx,'transitions').detach().numpy(),beta[0]+q.reshape(52,-1)@beta[1:],rtol=0,atol=1e-12))
    with torch.no_grad():a.out.fill_(.3)
    a(tx,'diagonal').sum().backward();off=1-torch.eye(m.RANK,dtype=torch.float64)
    check('blocked_offdiagonal_gradient_exact0',float((a.core.grad*off).norm())==0)
    a.zero_grad();a(tx,'transitions').sum().backward();check('active_offdiagonal_gradient_nonzero',float((a.core.grad*off).norm())>1e-8)
    fd=[]
    for parameter,index in [(a.core,(0,0,0,1)),(a.core,(2,3,2,2)),(a.main,(5,)),(a.out,(1,))]:
        a.zero_grad();loss=a(tx[:11],'transitions').square().mean();loss.backward();g=float(parameter.grad[index]);old=float(parameter[index].detach());h=1e-6
        with torch.no_grad():parameter[index]=old+h
        plus=float(a(tx[:11],'transitions').square().mean().detach())
        with torch.no_grad():parameter[index]=old-h
        minus=float(a(tx[:11],'transitions').square().mean().detach())
        with torch.no_grad():parameter[index]=old
        numerical=(plus-minus)/(2*h);err=abs(g-numerical);fd.append(dict(index=list(index),analytic=g,numerical=numerical,error=err));check('FD_'+str(index),err<1e-6)
    witness=m.Net(np.zeros(177));u=torch.zeros((1,22,8),dtype=torch.float64);u[0,0,0]=.8;u[0,1,0]=.7
    with torch.no_grad():
        witness.core.zero_();witness.core[0,0,0,1]=1;witness.core[1,0,1,0]=1;witness.left.zero_();witness.left[0]=1;witness.out.zero_();witness.out[0]=1
    dense=float(witness(u,'transitions').detach());diag=float(witness(u,'diagonal').detach());reversed_u=u.clone();reversed_u[:,[0,1]]=u[:,[1,0]]
    with torch.no_grad():saved=witness.core.clone();witness.core[0]=saved[1];witness.core[1]=saved[0]
    reverse=float(witness(reversed_u,'transitions').detach());check('ordered_channel_path_witness',dense>1e-6 and diag==0 and reverse==0)
    selected={};final={}
    for arm in ('diagonal','transitions'):
        c=dict(arm=arm,max_epochs=6,patience=6)
        selected[arm]=m.fit_predict(c,x[:52],y[:52],parent[:52],x[52:],parent[52:],names,901,selection_y=y[52:])
        s=selected[arm];check(arm+'_finite_curves_budget',len(s['curves'])<=7 and all(np.isfinite(r['fit_time_mae_min']) for r in s['curves']))
        final[arm]=m.fit_predict(c,x,y,parent,extreme,parent[52:],names,901,selected_settings=s['selected_settings'])
        f=final[arm];check(arm+'_ownrefit_clock',len(f['curves'])==s['selected_settings']['epochs']+1);check(arm+'_ownrefit_support',f['model'].prep.state()==m.Prep(x,names).state());check(arm+'_finite_positive_Iron_copy',np.isfinite(f['prediction']).all() and (f['prediction']>0).all() and np.array_equal(f['prediction'][:,0],parent[52:,0]))
        query=x[52:];model=s['learned_model'];p=model.predict(query,parent[52:]);check(arm+'_row_order_invariance',np.array_equal(model.predict(query[::-1],parent[52:][::-1])[::-1],p));check(arm+'_query_singleton_invariance',np.allclose(np.concatenate([model.predict(query[i:i+1],parent[52:][i:i+1]) for i in range(len(query))]),p,rtol=0,atol=1e-11))
        model.save(HERE/(arm+'_SYNTHETIC.pt'));loaded=m.Model.load(HERE/(arm+'_SYNTHETIC.pt'));check(arm+'_same_process_cold_bitwise',np.array_equal(loaded.predict(query,parent[52:]),p))
        np.savez(HERE/'SYNTHETIC_COLD_INPUT.npz',X=query,parent=parent[52:]);subprocess.run([sys.executable,'-X','utf8','-B',str(pathlib.Path(__file__).resolve()),'--cold',arm],check=True);check(arm+'_fresh_process_cold_bitwise',np.array_equal(np.load(HERE/(arm+'_SYNTHETIC_FRESH.npy'),allow_pickle=False),p))
    check('paired_origin_initial_hash',selected['diagonal']['diagnostics']['initial_net_sha256']==selected['transitions']['diagnostics']['initial_net_sha256'])
    check('paired_origin_curve_exact',selected['diagonal']['origin_curve']==selected['transitions']['origin_curve']);check('blocked_actual_core_offdiag0',selected['diagonal']['learned_model'].diagnostics(x[:52])['offdiagonal_raw_norm']==0);check('active_actual_core_offdiag_nonzero',selected['transitions']['learned_model'].diagnostics(x[:52])['offdiagonal_raw_norm']>0)
    changed=parent[:52].copy();changed[:,1]+=100
    repeated=m.fit_predict(dict(arm='transitions',max_epochs=6,patience=6),x[:52],y[:52],changed,x[52:],parent[52:],names,901,selection_y=y[52:]);check('parent_Time_not_in_training',m.digest(repeated['learned_model'].net)==m.digest(selected['transitions']['learned_model'].net))
    bad=[dict(arm='bad'),dict(max_epochs=True),dict(patience=401),dict(unknown=1)]
    for i,c in enumerate(bad):
        try:m.validate(c,1)
        except ValueError:passed.append('reject_bad_config_'+str(i))
        else:raise AssertionError('badconfig')
    for seed in (True,-1,1.5):
        try:m.validate({},seed)
        except ValueError:passed.append('reject_bad_seed_'+str(seed))
        else:raise AssertionError('badseed')
    report=dict(status='SYNTHETIC_ONLY_PASS',passed=passed,tests=len(passed),FD=fd,source_sha256=hashlib.sha256((HERE/'main.py').read_bytes()).hexdigest(),synthetic_fit_calls=5,synthetic_supervised_epochs=sum(v['diagnostics']['optimizer_epochs'] for v in [*selected.values(),*final.values(),repeated]),official_data_read=False,actual_training=False,seconds=time.monotonic()-tick,minimum_runtime_reserve_gib=5,preimport_gate_gib=5.9,native_threads=1)
    (HERE/'SYNTHETIC_REPORT.json').write_text(json.dumps(report,indent=2,allow_nan=False),'utf-8');print(json.dumps({k:report[k] for k in ('status','tests','seconds')}))
if __name__=='__main__':main()
