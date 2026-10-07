import os,sys,pathlib,json,ctypes,importlib.util,hashlib,math
sys.dont_write_bytecode=True
HERE=pathlib.Path(__file__).resolve().parent
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
def free():
    class S(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ('total','avail','page','availpage','virt','availvirt','extended')]
    s=S();s.length=ctypes.sizeof(s)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)):raise OSError('RAM query')
    return s.avail/2**30
def write(v):(HERE/'SYNTHETIC_CONTRACT_RESULTS.json').write_text(json.dumps(v,indent=2,allow_nan=False)+'\n',encoding='utf-8')
initial=free()
if initial<5.9:
    write(dict(status='DEFERRED_PRENUMERICAL_RAM',available_gib=initial,actual_data_loaded=False));sys.exit(0)
import psutil
cores=psutil.cpu_count(logical=True);busy=psutil.cpu_percent(interval=.5)
if cores*busy/100+1>min(20,cores-2):
    write(dict(status='DEFERRED_CPU',cores=cores,busy_percent=busy,actual_data_loaded=False));sys.exit(0)
import numpy as np
def load(p,name):
    sp=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);return m
m=load(HERE/'posterior_migration.py','migration')
old=load(HERE.parent/'after_cross_target_exchange_feedback/bayesian_partition.py','old')
results={};minimum=initial
def check(name,truth):
    global minimum
    minimum=min(minimum,free());assert minimum>=5
    if not truth:raise AssertionError(name)
    results[name]=True
rng=np.random.default_rng(13);x=rng.normal(size=(64,22));x[:,21]=np.arange(64)%3
names=['f'+str(i) for i in range(21)]+['spout_no']
y=np.c_[500+25*(x[:,0]>0)+14*x[:,1],100+3*x[:,2]]
parent=np.c_[y[:,0]+10,100+2*x[:,3]];q=x[:12].copy();qp=parent[:12].copy();qy=y[:12].copy()
c=m.DEFAULTS;z=m.Prep(x,names).transform(x);grid=m.make_grid(z,c)
stump=m.node(np.arange(len(x)),0,z,grid,c)
tree,_,_=m.proposal(stump,'grow',0,0,z,grid,c)
residual=(y[:,0]-np.median(y[:,0]))/y[:,0].std();tau=(.5/math.sqrt(32))**2
errors=[];flux=[];max_prior_change=0.
for i in range(len(tree['rules'])-1):
    out,qf,qr=m.change_proposal(tree,0,i,z,grid,c)
    reverse_rules=[r for r in out['rules'] if r!=out['rule']]
    back,bf,br=m.change_proposal(out,0,reverse_rules.index(tree['rule']),z,grid,c)
    a=m.log_accept(tree,out,qf,qr,residual,.2,tau);b=m.log_accept(out,back,bf,br,residual,.2,tau)
    errors.append(abs(a+b));pt=m.log_prior(tree)+m.log_marginal(tree,residual,.2,tau);po=m.log_prior(out)+m.log_marginal(out,residual,.2,tau)
    flux.append(abs((pt+qf+min(0.,a))-(po+bf+min(0.,b))))
    max_prior_change=max(max_prior_change,abs(m.log_prior(tree)-m.log_prior(out)))
    assert m.pack(back,True)==m.pack(tree,True)
    assert all(len(v['rows'])>=8 for v in m.leaves(out))
check('all_cherry_alternatives_reverse_and_minleaf',True)
check('detailed_balance_flux_max_le_1e12',max(flux)<1e-12)
check('log_accept_antisymmetry_le_1e12',max(errors)<1e-12)
check('no_mutation_of_source_tree',tree['rule']==tree['rules'][0])
unchanged,info=m.change_step(tree,residual,.2,tau,z,grid,c,np.random.default_rng(20),False)
check('control_veto_even_when_proposal_evaluated',m.pack(unchanged,True)==m.pack(tree,True) and info['proposed']==1 and info['accepted']==0)
a=m.fit_predict(dict(arm='veto_cherry'),x,y,parent,q,qp,names,m.SEED,selection_y=qy)
b=m.fit_predict(dict(arm='migrate_cherry'),x,y,parent,q,qp,names,m.SEED,selection_y=qy)
o=old.fit_predict(dict(arm='moving_partition'),x,y,parent,q,qp,names,m.SEED,selection_y=qy)
check('veto_matches_old_moving_prediction_bitwise',np.array_equal(a['prediction'],o['prediction']))
check('veto_matches_old_moving_full_curve',all(all(ra[k]==ro[k] for k in ro) for ra,ro in zip(a['curves'],o['curves'])))
check('arms_first40_full_curve_exact',a['curves'][:41]==b['curves'][:41])
check('migration_accepted_after40',b['diagnostics']['cherry_accepted_total']>0)
check('control_never_accepts_cherry',a['diagnostics']['cherry_accepted_total']==0)
check('both_time_bitwise_parent',all(np.array_equal(r['prediction'][:,1],qp[:,1]) for r in (a,b)))
changed=qp.copy();changed[:,0]=np.nan
check('parent_iron_unused',np.array_equal(b['model'].predict(q,changed),b['prediction']))
check('query_batch_invariant',np.array_equal(np.vstack([b['model'].predict(q[i:i+1],qp[i:i+1]) for i in range(len(q))]),b['prediction']))
for arm,r in [('veto_cherry',a),('migrate_cherry',b)]:
    path=HERE/(arm+'_synthetic_model.json');r['model'].save(path)
    check(arm+'_save_load_bitwise',np.array_equal(m.Model.load(path).predict(q,qp),r['prediction']))
    ref=m.fit_predict(dict(arm=arm),x,y,parent,q,qp,names,m.SEED,selected_settings=r['selected_settings'])
    check(arm+'_fresh_refit_same_data_exact',np.array_equal(ref['prediction'],r['prediction']))
    check(arm+'_refit_exact_selected_clock',len(ref['curves'])==r['selected_settings']['epochs']+1)
helper=load(HERE/'actual_engineering/run.py','helper')
check('helper_admits20cap',helper.resource_plan(22,80,6)['core_cap']==20)
for label,args in [('RAM',(22,0,5.89)),('CPU',(22,95,6))]:
    try:helper.resource_plan(*args);raise AssertionError('should defer')
    except RuntimeError:check('helper_defers_'+label,True)
write(dict(status='PASS',checks=results,count=len(results),initial_available_gib=initial,min_sampled_available_gib=minimum,cores=cores,busy_percent=busy,native_threads=1,full_synthetic_fits=5,official_data_loaded=False,actual_training_executed=False,detailed_balance_alternatives=len(flux),max_flux_error=max(flux),max_reverse_error=max(errors),max_child_prior_change=max_prior_change,accepted_migrations=b['diagnostics']['cherry_accepted_total'],source_sha256=hashlib.sha256((HERE/'posterior_migration.py').read_bytes()).hexdigest(),helper_sha256=hashlib.sha256((HERE/'actual_engineering/run.py').read_bytes()).hexdigest()))
print(json.dumps(dict(status='PASS',count=len(results),min_available_gib=minimum)))
