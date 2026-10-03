import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import json,subprocess,sys
from pathlib import Path
import numpy as np
import torch
from median_memory import fit_predict,Model,Net,median
p=Path(__file__).parent
if len(sys.argv)>1:
    arm=sys.argv[1];m=Model.load(p/(arm+'_synthetic.pt'));np.save(p/(arm+'_fresh.npy'),m.predict(np.load(p/'synthetic_query.npy'),np.load(p/'synthetic_parent.npy')));raise SystemExit
checks={}
loc=torch.tensor([[-1.,0.,2.]],dtype=torch.float64,requires_grad=True);s=torch.full_like(loc,.7,requires_grad=True);prob=torch.tensor([[.2,.5,.3]],dtype=torch.float64,requires_grad=True)
checks['implicit_gradcheck']=torch.autograd.gradcheck(median,(loc,s,prob),eps=1e-6,atol=3e-5,rtol=3e-4)
q=median(loc,s,prob);checks['cdf_root']=bool((((prob*torch.sigmoid((q[:,None]-loc)/s)).sum(1)-.5).abs()<1e-9).all())
checks['median_not_weighted_mean']=bool((q-(prob*loc).sum(1)).abs().max()>.01)
rng=np.random.default_rng(719);x=rng.normal(size=(72,3));x[:,2]=rng.integers(0,2,len(x));parent=np.tile([500.,100.],(72,1));y=parent.copy();y[:,1]=100+5*x[:,0]+rng.normal(size=len(x));query=x[:12].copy();qp=parent[:12].copy();sy=y[:12].copy()
np.save(p/'synthetic_query.npy',query);np.save(p/'synthetic_parent.npy',qp)
for arm in ('mean','median'):
    cfg=dict(arm=arm,max_epochs=3,patience=2,batch_size=24)
    a=fit_predict(cfg,x,y,parent,query,qp,['a','b','spout_no'],701,selection_y=sy)
    b=fit_predict(cfg,x,y,parent,query,qp,['a','b','spout_no'],701,selection_y=sy+np.array([0,2.]))
    checks[arm+'_fit_curve_inner_label_isolation']=all(u['fit_time_mae_min']==v['fit_time_mae_min'] for u,v in zip(a['curves'],b['curves']))
    fixed={**a['selected_settings'],'epochs':2};r=fit_predict(cfg,x,y,parent,query,qp,['a','b','spout_no'],701,selected_settings=fixed)
    checks[arm+'_positive_finite']=bool(np.isfinite(r['prediction']).all() and (r['prediction']>0).all())
    checks[arm+'_Iron_bitwise']=np.array_equal(r['prediction'][:,0],qp[:,0])
    changed=qp.copy();changed[:,1]=5000
    checks[arm+'_parent_Time_independent']=np.array_equal(r['prediction'],r['model'].predict(query,changed))
    checks[arm+'_batch_invariance']=np.array_equal(r['prediction'],np.concatenate([r['model'].predict(query[:5],qp[:5]),r['model'].predict(query[5:],qp[5:])]))
    m=r['model'];tx=torch.from_numpy(m.memory);labels=torch.from_numpy(m.labels)
    with torch.no_grad():_,weights=m.net(tx[:4],tx,labels,torch.arange(4))
    checks[arm+'_self_mask_exact']=bool((weights[torch.arange(4),torch.arange(4)]==0).all())
    r['model'].save(p/(arm+'_synthetic.pt'));fresh=Model.load(p/(arm+'_synthetic.pt'))
    checks[arm+'_same_process_bitwise']=np.array_equal(r['prediction'],fresh.predict(query,qp))
    cp=subprocess.run([sys.executable,'-X','utf8','-B',str(__file__),arm],capture_output=True,text=True)
    checks[arm+'_fresh_process_bitwise']=cp.returncode==0 and np.array_equal(r['prediction'],np.load(p/(arm+'_fresh.npy')))
tail=torch.tensor([[0.,0.,0.,0.,10.]]);weight=torch.full_like(tail,.2);tmed=median(tail,torch.full_like(tail,.1),weight)
checks['skew_support_median_resists_tail']=bool(tmed[0]<.1 and (weight*tail).sum()>1.)
checks['runtime_threads_one']=torch.get_num_threads()==1
assert all(checks.values()),checks
p.joinpath('SYNTHETIC_REPORT.json').write_text(json.dumps(dict(scope='synthetic only; not actual dataset engineering',checks=checks),indent=2),'utf-8');print(json.dumps(checks))
