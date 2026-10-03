import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import json
from pathlib import Path
import numpy as np
import torch
from regime_risk import fit_predict,Model,risk
p=Path(__file__).parent
rng=np.random.default_rng(701);x=rng.normal(size=(160,3));x[:32,0]+=4;x[:,2]=rng.integers(0,2,len(x));parent=np.tile([500.,100.],(160,1));y=parent.copy();y[:,1]+=3*np.tanh(x[:,0])+rng.normal(size=160)
q=x[:24].copy();qp=parent[:24];sy=y[:24]
checks={}
for arm in ('mean','entropic'):
    cfg=dict(arm=arm,max_epochs=5,patience=3,min_group=8)
    a=fit_predict(cfg,x,y,parent,q,qp,['a','b','spout_no'],17,selection_y=sy)
    b=fit_predict(cfg,x,y,parent,q,qp,['a','b','spout_no'],17,selection_y=sy+np.array([0,2.]))
    checks[arm+'_first_fit_curve_same_under_inner_label_change']=all(u['fit_objective']==v['fit_objective'] for u,v in zip(a['curves'],b['curves']))
    fixed={**a['selected_settings'],'epochs':2}
    ref=fit_predict(cfg,x,y,parent,q,qp,['a','b','spout_no'],17,selected_settings=fixed)
    ref['model'].save(p/(arm+'_synthetic.pt'));fresh=Model.load(p/(arm+'_synthetic.pt'))
    checks[arm+'_roundtrip_bitwise']=np.array_equal(ref['prediction'],fresh.predict(q,qp))
    checks[arm+'_iron_bitwise']=np.array_equal(ref['prediction'][:,0],qp[:,0])
    zero=fit_predict(cfg,x,y,parent,q,qp,['a','b','spout_no'],17,selected_settings={**a['selected_settings'],'epochs':0})
    checks[arm+'_initial_zero']=np.array_equal(zero['prediction'],qp)
    checks[arm+'_regime_replay']=np.array_equal(ref['model'].regimes(q),fresh.regimes(q))
    checks[arm+'_finite']=np.isfinite(ref['prediction']).all().item()
e=torch.tensor([1.,1.,5.,5.],requires_grad=True);g=torch.tensor([0,0,1,1]);a,_,w=risk(e,g,.5,'entropic');b,_,_=risk(e,g,.5,'mean');checks['risk_prioritizes_high_error']=bool(w[1]>w[0] and a>b);a.backward();checks['risk_gradient_finite']=bool(torch.isfinite(e.grad).all())
try:fit_predict({},x,y,parent,q,qp,['a','b','spout_no'],17)
except ValueError:checks['refit_selection_xor']=True
else:checks['refit_selection_xor']=False
assert all(checks.values()),checks
p.joinpath('SYNTHETIC_REPORT.json').write_text(json.dumps(dict(scope='synthetic only; no actual data fit',checks=checks,native_threads=torch.get_num_threads()),indent=2),encoding='utf-8')
print(json.dumps(checks))
