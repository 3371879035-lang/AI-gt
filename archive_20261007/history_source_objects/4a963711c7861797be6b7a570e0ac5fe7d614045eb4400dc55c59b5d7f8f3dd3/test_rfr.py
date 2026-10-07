"""Necessary numerical and isolation checks; no official label read."""
import hashlib,json,pickle
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from rfr_model import RFRModel,head_solve,functional_block,line_search,loss_derivatives

def run():
    rng=np.random.default_rng(915);checks={}
    phi=rng.normal(size=(80,7));target=rng.normal(size=(80,2))
    for kind in ('mse','smooth_absolute'):
        head,stat=head_solve(phi,target,kind)
        checks[kind+'_head_stationary']=max(stat['head_stationarity'])<=1e-8
        direction=rng.normal(size=target.shape)
        alpha=line_search(np.column_stack((np.ones(80),phi))@head,direction,target,kind,.01)
        before=loss_derivatives(np.column_stack((np.ones(80),phi))@head-target,kind,.01)[0].mean()
        after=loss_derivatives(np.column_stack((np.ones(80),phi))@head+alpha*direction-target,kind,.01)[0].mean()
        checks[kind+'_convex_line_search']=after<=before+1e-12
    head,_=head_solve(phi,target,'smooth_absolute')
    pred=np.column_stack((np.ones(80),phi))@head
    _,g,_=loss_derivatives(pred-target,'smooth_absolute',.01)
    direction=rng.normal(size=phi.shape);epsilon=1e-6
    f=lambda p:loss_derivatives(np.column_stack((np.ones(80),p))@head-target,'smooth_absolute',.01)[0].sum()/80
    fd=(f(phi+epsilon*direction)-f(phi-epsilon*direction))/(2*epsilon)
    analytic=float(np.sum((g@head[1:].T)*direction)/80)
    checks['functional_gradient_direction']=np.isclose(fd,analytic,atol=1e-7,rtol=1e-6)
    features=rng.normal(size=(80,10));A,event=functional_block(features,phi,head,target,'smooth_absolute',.01,.0001)
    checks['negative_functional_alignment']=event['direction_alignment']>0
    negative=-np.sqrt(80)*(g@head[1:].T)/np.linalg.norm(g@head[1:].T)
    stationarity=np.max(np.abs(features.T@(features@A-negative)/80+.0001*A))
    checks['functional_ridge_normal_equation']=stationarity<1e-10
    raw=rng.normal(size=(120,22));y=np.column_stack((400+10*raw[:,0]+7*raw[:,1]*raw[:,2],120+8*raw[:,3]+4*np.sin(raw[:,4])))
    x=np.column_stack((raw,np.full((120,2),np.nan)))
    cfg=dict(max_layers=3,width=40,random_features=48,risk='smooth_absolute')
    a=RFRModel(cfg);hist=a.fit(x[:90],y[:90],fixed=3,seed=45)
    prediction=a.predict(x[90:]);restored=pickle.loads(pickle.dumps(a,protocol=5))
    checks['save_load_exact']=np.array_equal(prediction,restored.predict(x[90:]))
    changed=x[90:].copy();changed[:,22:]=1e99
    checks['direct_parent_slots_physically_ignored']=np.array_equal(prediction,a.predict(changed))
    split=np.vstack((a.predict(x[90:99]),a.predict(x[99:])))
    checks['query_group_invariance']=np.allclose(prediction,split,rtol=1e-12,atol=1e-12)
    class ForbiddenSelection:
        def __getitem__(self,key):raise AssertionError('fixed read selection')
    b=RFRModel(cfg);b.fit(x[:90],y[:90],selection=ForbiddenSelection(),fixed=3,seed=45)
    checks['fixed_never_reads_selection']=np.array_equal(prediction,b.predict(x[90:]))
    checks['fit_statistics_frozen']=np.array_equal(a.center,raw[:90].mean(0)) and np.array_equal(a.scale,np.maximum(raw[:90].std(0),1e-8))
    checks['hidden_representation_actually_moves']=all(c.get('representation_change_rms',1)>0 for c in hist['curves'])
    checks['fixed_representation_control']=RFRModel(dict(cfg,mechanism='fixed')).fit(x[:90],y[:90],fixed=3,seed=45)['steps']==0
    checks['positive_finite_dual']=bool(np.isfinite(prediction).all() and np.all(prediction>0))
    assert all(checks.values()),checks
    root=Path(__file__).resolve().parent
    result=dict(status='necessary_engineering_checks_passed',checks={k:bool(v) for k,v in checks.items()},passed=len(checks),
                model_sha256=hashlib.sha256((root/'rfr_model.py').read_bytes()).hexdigest(),official_data_read=False)
    (root/'TESTS.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False))
if __name__=='__main__':
    with threadpool_limits(1):run()
