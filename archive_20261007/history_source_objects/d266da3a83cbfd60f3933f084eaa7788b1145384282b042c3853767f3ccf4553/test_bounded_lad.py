"""Synthetic contracts only; no real artifacts or labels are opened."""
import os, json, hashlib
from pathlib import Path
import psutil
HERE=Path(__file__).resolve().parent
def main():
    busy=psutil.cpu_percent(interval=1.)
    gate={'available_GiB':psutil.virtual_memory().available/2**30,
          'logical_cpu':os.cpu_count(),'estimated_spare_cpu':os.cpu_count()*(1-busy/100),
          'check_count':1,'sample_seconds':1.}
    gate['passed']=gate['available_GiB']>=5.9 and gate['estimated_spare_cpu']>=2
    report={'resource_gate':gate,'real_data_read':False,'model_loaded':False,'training':False}
    if not gate['passed']:
        report['status']='SOURCE_ONLY_RESOURCE_GATE'; (HERE/'BOUNDED_CONTRACTS.json').write_text(json.dumps(report,indent=2)); return
    import numpy as np
    from bounded_lad import solve,solve_bounded_lad
    rng=np.random.default_rng(618); tests=[]
    D=np.c_[np.ones(45),rng.normal(size=(45,3))]
    y=10+D@np.array([.5,.4,-.2,.3])+rng.normal(scale=.2,size=45)
    warm=np.array([.8,.8,-.6,.5]); result=solve(D,y,warm,offset=10.)
    assert result['certificate']['optimized_fit_risk']<=result['certificate']['warm_fit_risk']+1e-9
    assert abs(result['beta']).sum()<=abs(warm).sum()+1e-9
    tests.append('warm feasible at fixed budget boundary; optimum not worse')
    zero=solve(D.copy(),y,warm.copy(),offset=10.)
    assert abs(zero['certificate']['optimized_fit_risk']-result['certificate']['optimized_fit_risk'])<1e-12
    tests.append('zero body step identical risk/objective/budget')
    direction=rng.normal(size=D.shape); eps=1e-5
    plus=solve(D+eps*direction,y,warm,offset=10.)['certificate']['optimized_fit_risk']
    minus=solve(D-eps*direction,y,warm,offset=10.)['certificate']['optimized_fit_risk']
    fd=(plus-minus)/(2*eps); analytic=float((result['sensitivity']*direction).sum())
    assert abs(fd-analytic)<1e-7,(fd,analytic)
    tests.append('synthetic optimal-dual directional derivative vs reoptimized centered difference')
    step=1e-3; next_result=solve(D-step*result['sensitivity'],y,warm,offset=10.)
    assert next_result['certificate']['optimized_fit_risk']<result['certificate']['optimized_fit_risk']-1e-10
    tests.append('dual envelope body descent followed by reoptimization decreases actual same risk')
    duplicate=np.c_[D,D[:,1],np.zeros(len(D))]; dupwarm=np.r_[warm,0.,0.]
    dup=solve(duplicate,y,dupwarm,offset=10.)
    assert len(dup['beta'])==6 and dup['sensitivity'].shape==duplicate.shape
    assert abs(dup['certificate']['optimized_fit_risk']-result['certificate']['optimized_fit_risk'])<1e-9
    tests.append('duplicate and masked-zero raw columns retained with original L1 coordinates')
    # A scaled duplicate cannot be dropped via rank reduction: raw L1 cost differs.
    raw=np.tile([1.,100.,0.],(8,1)); yy=np.full(8,5.); ww=np.array([1.,0.,0.])
    kept=solve(raw,yy,ww); deleted=solve(raw[:,:1],yy,ww[:1])
    assert kept['certificate']['optimized_fit_risk']<1e-10
    assert deleted['certificate']['optimized_fit_risk']>.7
    tests.append('dependent scaled raw column cannot be deleted under coordinate L1 budget')
    z=solve(D,y,np.zeros(4),offset=10.)
    assert np.max(abs(z['beta']))<1e-10
    tests.append('zero budget binds every coordinate including bias')
    tightwarm=np.array([.1,.15,-.15,.1]); tight=solve(D,y,tightwarm,offset=10.)
    assert tight['certificate']['budget_dual']< -1e-6
    assert abs(tight['certificate']['head_L1']-abs(tightwarm).sum())<1e-9
    tightplus=solve(D+eps*direction,y,tightwarm,offset=10.)['certificate']['optimized_fit_risk']
    tightminus=solve(D-eps*direction,y,tightwarm,offset=10.)['certificate']['optimized_fit_risk']
    tightfd=(tightplus-tightminus)/(2*eps); tightdual=float((tight['sensitivity']*direction).sum())
    assert abs(tightfd-tightdual)<1e-7,(tightfd,tightdual)
    tests.append('active nonzero fixed L1 budget dual and reoptimized envelope derivative')
    target=(y-10.)/2.; weight=2./y.mean(); normalized_design=D/2.
    api=solve_bounded_lad(normalized_design,target,abs(warm).sum(),weight=weight)
    assert abs(api['objective']-result['certificate']['optimized_fit_risk'])<1e-10
    assert api['residual_sensitivity'].shape==(len(D),)
    assert np.max(abs(api['envelope_design_gradient']-api['residual_sensitivity'][:,None]*api['beta']))<1e-12
    api_direction=direction/2.
    apip=solve_bounded_lad(normalized_design+eps*api_direction,target,abs(warm).sum(),weight=weight)
    apim=solve_bounded_lad(normalized_design-eps*api_direction,target,abs(warm).sum(),weight=weight)
    assert abs((apip['objective']-apim['objective'])/(2*eps)-float((api['envelope_design_gradient']*api_direction).sum()))<1e-7
    tests.append('worker normalized API equals physical WMAPE with weight and envelope sign verified')
    report.update(status='SYNTHETIC_CONTRACTS_PASS',contracts=tests,directional_check={'finite_difference':fd,'dual':analytic},
                  example_certificate=result['certificate'],active_budget_certificate=tight['certificate'],source_hashes={name:hashlib.sha256((HERE/name).read_bytes()).hexdigest() for name in ('bounded_lad.py','test_bounded_lad.py')})
    (HERE/'BOUNDED_CONTRACTS.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps({'status':report['status'],'contracts':len(tests),'source_hashes':report['source_hashes']}))
if __name__=='__main__':main()
