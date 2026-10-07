"""One generated original-worker pair only; no official data or model loads."""
import os,sys,ctypes,pathlib,json,hashlib,importlib.util,subprocess,time,math
sys.dont_write_bytecode=True
HERE=pathlib.Path(__file__).resolve().parent;ROOT=HERE.parents[1]
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def free():
    class S(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ('total','avail','page','availpage','virt','availvirt','extended')]
    s=S();s.length=ctypes.sizeof(s);ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s));return s.avail/2**30
def load(p,name):
    spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def main():
    if free()<5.9:raise MemoryError('Synthetic preimport5.9GiB')
    import psutil
    cores=psutil.cpu_count();busy=psutil.cpu_percent(interval=.5)*cores/100
    if busy+1>min(20,cores-2):raise RuntimeError('Synthetic CPU admission defer no wait')
    import numpy as np
    from scipy.integrate import quad
    m=load(HERE/'bayesian_partition.py','_synthetic_partition')
    if len(sys.argv)>1:
        arm=sys.argv[1];p=m.Model.load(HERE/'SYNTHETIC'/('model_'+arm+'.json')).predict(np.load(HERE/'SYNTHETIC/x.npy'),np.load(HERE/'SYNTHETIC/parent.npy'))
        np.save(HERE/'SYNTHETIC'/('fresh_'+arm+'.npy'),p);return
    (HERE/'SYNTHETIC').mkdir(exist_ok=True);checks=[];minram=free();rss=0;me=psutil.Process();tick=time.monotonic()
    def guard():
        nonlocal minram,rss
        minram=min(minram,free());rss=max(rss,me.memory_info().rss/2**30)
        if minram<5 or (HERE/'STOP').exists() or (ROOT/'STOP').exists():raise RuntimeError('Synthetic resource/STOP')
    def check(label,value):
        if not bool(value):raise AssertionError(label)
        checks.append(label)
    # Numerical contracts independently integrate conjugate likelihood and
    # reverse every enumerated grow proposal in a tiny feasible tree.
    r=np.array([-.3,.2,.1]);s2=.7;t2=.2;mu,v,logz=m.normal_stats(r,s2,t2)
    integral=quad(lambda a:math.exp(-.5*float(((r-a)**2).sum())/s2-.5*a*a/t2)/(math.sqrt(2*math.pi*s2)**len(r)*math.sqrt(2*math.pi*t2)),-10,10,epsabs=1e-12)[0]
    check('Gaussian collapsed leaf evidence matches quadrature',abs(math.log(integral)-logz)<1e-10)
    check('conjugate conditional mean variance',abs(v-1/(3/s2+1/t2))<1e-14 and abs(mu-v*r.sum()/s2)<1e-14)
    z=np.repeat(np.array([[0.],[1.],[2.],[3.]]),8,axis=0);grid=[(0,.5),(0,1.5),(0,2.5)];c=m.DEFAULTS.copy();tree=m.node(np.arange(32),0,z,grid,c);res=np.linspace(-1,1,32)
    errs=[]
    for k in range(3):
        out,qf,qr=m.proposal(tree,'grow',0,k,z,grid,c);back,pf,pr=m.proposal(out,'prune',0,0,z,grid,c)
        a=m.log_accept(tree,out,qf,qr,res,.8,.1);b=m.log_accept(out,back,pf,pr,res,.8,.1);errs.append(abs(a+b))
        check('grow prune exact reverse rule '+str(k),m.pack(tree,True)==m.pack(back,True) and abs(qf-pr)<1e-14 and abs(qr-pf)<1e-14)
    check('MH detailed-balance log-ratio antisymmetry',max(errs)<1e-12)
    means=np.array([[-2.,4.],[1.,4.],[3.,4.]]);sigmas=np.array([.3,1.,2.]);median=m.mixture_median(means,sigmas)
    check('mixture median CDF residual',np.max(np.abs(m.ndtr((median[None]-means)/sigmas[:,None]).mean(0)-.5))<1e-13)
    check('identical component means exact median',median[1]==4.)
    check('median permutation invariant within reduction precision',np.max(np.abs(median-m.mixture_median(means[::-1],sigmas[::-1])))<1e-12)
    rng=np.random.default_rng(192);names=['f'+str(i) for i in range(21)]+['spout_no'];x=rng.normal(size=(96,22));x[:,21]=np.arange(96)%3
    y=np.c_[500+35*(x[:,0]>0)-20*(x[:,1]>0)+rng.normal(0,2,96),120+2*x[:,2]];parent=np.c_[np.full(96,520.),120+2*x[:,2]]
    a=np.arange(48);b=np.arange(48,64);tr=np.arange(64);va=np.arange(64,96);legal=y.copy();legal[va]=np.nan
    indices=dict(selection_train_idx=a,selection_valid_idx=b,train_idx=tr,valid_idx=va);parents=dict(selection_train_oof=parent[a],selection_valid_pred=parent[b],train_oof=parent[tr],valid_pred=parent[va])
    check('original worker pinned',sha(ROOT/'worker_template.py')=='b59f109a5a4bbf8d947f1f24ed8f9ced4b77912bb5bf897802e7783ef14faa51')
    worker=load(ROOT/'worker_template.py','_synthetic_original_worker');results={};burn=[]
    np.save(HERE/'SYNTHETIC/x.npy',x[va]);np.save(HERE/'SYNTHETIC/parent.npy',parent[va])
    for arm in ('frozen_partition','moving_partition'):
        selected,final=worker.learning_calls(m,dict(arm=arm),x,legal,parents,names,indices,m.SEED,callback=guard)
        check(arm+' outer remains NaN',np.isnan(legal[va]).all())
        check(arm+' finite positive physical outputs',np.isfinite(final['prediction']).all() and (final['prediction']>0).all())
        check(arm+' Time bitwise copy',np.array_equal(final['prediction'][:,1],parent[va,1]))
        changed=parent[va].copy();changed[:,0]=np.nan
        check(arm+' parent Iron unused',np.array_equal(final['prediction'],final['model'].predict(x[va],changed)))
        changed[:,1]+=17;changedpred=final['model'].predict(x[va],changed)
        check(arm+' parent Time only copy',np.array_equal(changedpred[:,0],final['prediction'][:,0]) and np.array_equal(changedpred[:,1],changed[:,1]))
        check(arm+' own refit prep and center',np.array_equal(final['model'].prep.center,m.Prep(x[tr],names).center) and final['model'].center==np.median(y[tr,0]))
        check(arm+' selected clock frozen ownrefit',len(final['curves'])==selected['selected_settings']['epochs']+1)
        eligible=[v for v in selected['curves'] if 'selection_iron_mae_t' in v];ep=selected['selected_settings']['epochs'];chosen=next(v for v in eligible if v['epoch']==ep)
        check(arm+' exact minimum physical Iron clock',chosen['selection_iron_mae_t']==min(v['selection_iron_mae_t'] for v in eligible))
        check(arm+' query batch invariant',np.array_equal(final['prediction'],np.vstack([final['model'].predict(x[[j]],parent[[j]]) for j in va])))
        path=HERE/'SYNTHETIC'/('model_'+arm+'.json');final['model'].save(path)
        check(arm+' same-process JSON cold bitwise',np.array_equal(final['prediction'],m.Model.load(path).predict(x[va],parent[va])))
        if free()<5.9:raise MemoryError('Fresh synthetic child RAM')
        child=subprocess.run([sys.executable,'-X','utf8','-B',str(HERE/'test_synthetic.py'),arm],capture_output=True,text=True)
        check(arm+' fresh-process JSON cold bitwise',child.returncode==0 and np.array_equal(final['prediction'],np.load(HERE/'SYNTHETIC'/('fresh_'+arm+'.npy'))))
        burn.append(selected['diagnostics']['burn_topology_sha256']);results[arm]=dict(selected_settings=selected['selected_settings'],selection_diagnostics=selected['diagnostics'],refit_diagnostics=final['diagnostics'],selection=selected['curves'],refit=final['curves'])
    check('identical burn-in partition both arms',burn[0]==burn[1])
    check('control zero accepted topology after burn-in',results['frozen_partition']['selection_diagnostics']['accepted_after_burn_in']==0)
    check('treatment active accepted topology after burn-in',results['moving_partition']['selection_diagnostics']['accepted_after_burn_in']>0)
    for bad in (dict(trees=64),dict(arm='other'),dict(max_epochs=161)):
        try:m.fit_predict(bad,x[a],y[a],parent[a],x[b],parent[b],names,m.SEED,selection_y=y[b])
        except ValueError:checks.append('reject recipe '+str(bad))
        else:raise AssertionError('Loose recipe')
    try:m.fit_predict({},x[a],y[a],parent[a],x[b],parent[b],names,m.SEED+1,selection_y=y[b])
    except ValueError:checks.append('reject changed seed')
    else:raise AssertionError('Loose seed')
    report=dict(status='GENERATED_ONLY_PASS',model_sha256=sha(HERE/'bayesian_partition.py'),test_sha256=sha(__file__),checks=checks,count=len(checks),actual_data_or_models_loaded=False,generated_original_worker_fit_calls=4,max_sweeps_640=True,min_sampled_available_gib=minram,max_sampled_rss_gib=rss,seconds=time.monotonic()-tick,resources=dict(logical_cores=cores,estimated_busy_cores=busy,native_threads=1,cap=min(20,cores-2)),numeric=dict(max_reverse_log_ratio_error=max(errs),collapsed_log_evidence_error=abs(math.log(integral)-logz)))
    (HERE/'SYNTHETIC_CURVES.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n','utf-8');(HERE/'SYNTHETIC_CONTRACT_RESULTS.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n','utf-8');print(json.dumps(report),flush=True)
if __name__=='__main__':main()
