import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import copy,hashlib,json,pickle
from pathlib import Path
import numpy as np
from rfr_model import RFRModel,roles,cross_heads,cross_gradient,fit_direction,loss_derivatives,line_search
from legacy_rfr import RFRModel as Legacy
ROOT=Path(__file__).resolve().parent
def main():
    rng=np.random.default_rng(117);x=rng.normal(size=(120,22));y=np.column_stack((5+.8*x[:,0],10+.4*x[:,1]))
    ids=np.array(['actual-test-'+str(i) for i in range(len(x))]);rr=roles(ids,20261003);units=y.mean(0)
    phi=rng.normal(size=(len(x),8));cp,eff,G,heads,stat=cross_gradient(phi,y,rr,units);checks={}
    checks['roles_disjoint_exhaustive']=set(rr[0])&set(rr[1])==set() and set(np.r_[rr[0],rr[1]])==set(range(len(x)))
    perm=rng.permutation(len(ids));rrp=roles(ids[perm],20261003)
    checks['roles_ID_stable_label_blind']=set(ids[rr[0]])==set(ids[perm][rrp[0]])
    try:roles(np.r_[ids[:-1],ids[0]],0);ok=False
    except ValueError:ok=True
    checks['duplicate_ID_rejected']=ok
    altered=y.copy();altered[rr[1],:]*=3
    _,_,ah,_=cross_heads(phi,altered,rr,altered.mean(0))
    checks['opposite_role_labels_absent_from_head_A_and_units']=np.array_equal(heads[0]['coefficients'],ah[0]['coefficients']) and np.array_equal(heads[0]['units'],ah[0]['units'])
    checks['head_stationarity']=stat['cross_head_stationarity']<=1e-8
    v=rng.normal(size=phi.shape);eps=1e-6;pd=np.einsum('nw,nwt->nt',v,eff)
    obj=lambda a:float(loss_derivatives(cp+a*pd-y/units,'smooth_absolute',.01)[0].sum()/len(x))
    checks['partial_functional_gradient_finite_difference']=np.isclose((obj(eps)-obj(-eps))/(2*eps),np.sum(G*v)/len(x),rtol=1e-6,atol=1e-7)
    F=np.tanh(rng.normal(size=(len(x),24)));A,event=fit_direction(F,G);d=F@A
    checks['normalized_gradient_projection_descends']=event['direction_alignment']>0
    pdir=np.einsum('nw,nwt->nt',d,eff);alpha=line_search(cp,pdir,y/units,'smooth_absolute',.01)
    risk=lambda a:float(loss_derivatives(cp+a*pdir-y/units,'smooth_absolute',.01)[0].mean())
    checks['actual_cross_head_convex_line_search']=risk(.5*alpha)<=risk(0)+1e-12 and alpha>=0
    _,deriv,_=loss_derivatives(cp+alpha*pdir-y/units,'smooth_absolute',.01)
    checks['line_search_stationarity']=abs(float(np.mean(np.sum(deriv*pdir,axis=1))))<=1e-7
    cfg=dict(id='RFR_crossfit',mechanism='crossfit_representation',risk='smooth_absolute',width=64,random_features=128,max_layers=64,check_every=1)
    m=RFRModel(cfg);h=m.fit(x,y,fixed=3,seed=20261003,fit_ids=ids)
    original=Legacy(dict(cfg,id='RFR_absolute',mechanism='representation'));original.fit(x,y,fixed=0,seed=20261003)
    checks['same_initial_random_representation']=np.array_equal(m.initial_matrix,original.initial_matrix) and np.array_equal(m.initial_bias,original.initial_bias)
    checks['actual_representation_and_function_movement']=any(r.get('representation_change_rms',0)>1e-10 for r in h['curves']) and not np.array_equal(m.predict(x),original.predict(x))
    checks['FIT_convex_head_and_frozen_cross_risk_valid']=all(max(r['head_stationarity'])<=1e-8 and r.get('cross_head_stationarity',0)<=1e-8 and r.get('cross_fixed_head_loss_after',0)<=r.get('cross_fixed_head_loss_before',0)+1e-10 for r in h['curves'])
    p=m.predict(x[:12]);checks['save_load_exact']=np.array_equal(p,pickle.loads(pickle.dumps(m,protocol=5)).predict(x[:12]))
    sentinel=np.column_stack((x[:12],np.full((12,2),np.nan)));checks['direct_ignores_NaN_teacher_slots']=np.array_equal(p,m.predict(sentinel))
    other=RFRModel(cfg);oh=other.fit(x,y,fixed=3,seed=20261003,fit_ids=ids,selection=(x[:10],np.full((10,2),np.nan)))
    checks['fixed_selection_targets_physically_unused']=h==oh and np.array_equal(other.predict(x),m.predict(x))
    before=pickle.dumps(m,protocol=5);m.predict(x[:2]*100);checks['query_cannot_update_FIT_state']=before==pickle.dumps(m,protocol=5)
    checks['query_group_invariance']=np.allclose(m.predict(x[:12]),np.vstack([m.predict(row[None,:]) for row in x[:12]]),rtol=1e-12,atol=1e-12)
    controlcfg=dict(cfg,id='RFR_absolute',mechanism='representation');a=RFRModel(controlcfg);b=Legacy(controlcfg)
    ha=a.fit(x,y,fixed=3,seed=20261003,fit_ids=ids);hb=b.fit(x,y,fixed=3,seed=20261003)
    checks['actual_legacy_control_trajectory_exact']=ha==hb and np.array_equal(a.predict(x),b.predict(x))
    checks={k:bool(v) for k,v in checks.items()}
    result=dict(checks=checks,checks_count=len(checks),model_sha256=hashlib.sha256((ROOT/'rfr_model.py').read_bytes()).hexdigest(),no_official_FIT_read=True)
    (ROOT/'TESTS.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print(json.dumps(result,indent=2))
    if not all(checks.values()):raise ValueError('Necessary check failed')
if __name__=='__main__':main()
