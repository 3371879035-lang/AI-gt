import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import json,subprocess,sys
from pathlib import Path
import numpy as np
import torch
from response_transport import fit_predict,Model,Net,median,landmarks
p=Path(__file__).parent
if len(sys.argv)>1:
    arm=sys.argv[1];m=Model.load(p/(arm+'_synthetic.pt'));np.save(p/(arm+'_fresh.npy'),m.predict(np.load(p/'synthetic_query.npy'),np.load(p/'synthetic_parent.npy')));raise SystemExit
checks={};rng=np.random.default_rng(719);x=rng.normal(size=(80,3));x[:,2]=rng.integers(0,2,len(x));parent=np.tile([500.,100.],(80,1));y=parent.copy();y[:,1]=100+5*x[:,0]+rng.normal(size=len(x));query=x[:12].copy();qp=parent[:12].copy();sy=y[:12].copy()
np.save(p/'synthetic_query.npy',query);np.save(p/'synthetic_parent.npy',qp)
for arm in ('ordered','reciprocal'):
    cfg=dict(arm=arm,max_epochs=3,patience=2,batch_size=24,anchors=16)
    a=fit_predict(cfg,x,y,parent,query,qp,['a','b','spout_no'],701,selection_y=sy)
    b=fit_predict(cfg,x,y,parent,query,qp,['a','b','spout_no'],701,selection_y=sy+np.array([0,2.]))
    checks[arm+'_fit_curve_inner_label_isolation']=all(u['fit_time_mae_min']==v['fit_time_mae_min'] for u,v in zip(a['curves'],b['curves']))
    fixed={**a['selected_settings'],'epochs':2};r=fit_predict(cfg,x,y,parent,query,qp,['a','b','spout_no'],701,selected_settings=fixed)
    checks[arm+'_positive_finite']=bool(np.isfinite(r['prediction']).all() and (r['prediction']>0).all())
    checks[arm+'_Iron_bitwise']=np.array_equal(r['prediction'][:,0],qp[:,0])
    changed=qp.copy();changed[:,1]=5000;checks[arm+'_parent_Time_independent']=np.array_equal(r['prediction'],r['model'].predict(query,changed))
    checks[arm+'_batch_invariance']=np.array_equal(r['prediction'],np.concatenate([r['model'].predict(query[:5],qp[:5]),r['model'].predict(query[5:],qp[5:])]))
    m=r['model'];tx=torch.from_numpy(m.memory);labels=torch.from_numpy(m.labels)
    with torch.no_grad():_,weights,_=m.net(tx[:4],tx,labels,torch.arange(4))
    checks[arm+'_self_mask_exact']=bool((weights[torch.arange(4),torch.arange(4)]==0).all());checks[arm+'_CDF_root']=r['diagnostics']['max_CDF_residual']<1e-5
    r['model'].save(p/(arm+'_synthetic.pt'));fresh=Model.load(p/(arm+'_synthetic.pt'));checks[arm+'_same_process_bitwise']=np.array_equal(r['prediction'],fresh.predict(query,qp))
    cp=subprocess.run([sys.executable,'-X','utf8','-B',str(__file__),arm],capture_output=True,text=True);checks[arm+'_fresh_process_bitwise']=cp.returncode==0 and np.array_equal(r['prediction'],np.load(p/(arm+'_fresh.npy')))
    # Zero training steps tests lawful fit-local complete initialization.
    zero={**fixed,'epochs':0};z=fit_predict(cfg,x,y,parent,query,qp,['a','b','spout_no'],701,selected_settings=zero)
    shifted=y.copy();shifted[:,1]+=32.;t=fit_predict(cfg,x,shifted,parent,query,qp,['a','b','spout_no'],701,selected_settings=zero);checks[arm+'_target_translation']=np.allclose(t['prediction'][:,1]-z['prediction'][:,1],32.,atol=1e-6)
# Structural algebra tested after random nonzero pair output weights.
a=torch.randn(9,3);b=torch.randn(9,3)
for arm in ('ordered','reciprocal'):
    net=Net(3,dict(arm=arm,width=8),np.zeros(3));torch.nn.init.normal_(net.body[-1].weight);torch.nn.init.normal_(net.body[-1].bias)
    with torch.no_grad():err=(net.transport(a,b)+net.transport(b,a)).abs().max();selferr=net.transport(a,a).abs().max()
    checks[arm+'_reciprocity_constraint']=bool(err==0 and selferr==0) if arm=='reciprocal' else bool(err>1e-4 or selferr>1e-4)
# Transport moves support values and permits extrapolation beyond original targets.
xx=np.linspace(-1,1,40)[:,None];yy=np.c_[np.full(40,500.),100+20*xx[:,0]];pp=np.tile([500.,100.],(40,1));cfg=dict(arm='reciprocal',max_epochs=0,anchors=16);settings={**__import__('response_transport').DEFAULTS,**cfg,'epochs':0}
e=fit_predict(cfg,xx,yy,pp,np.array([[3.]]),pp[:1],['x'],701,selected_settings=settings);checks['transport_extrapolates_support']=e['prediction'][0,1]>yy[:,1].max()+20
checks['runtime_threads_one']=torch.get_num_threads()==1
checks={k:bool(v) for k,v in checks.items()}
assert all(checks.values()),checks
p.joinpath('SYNTHETIC_REPORT.json').write_text(json.dumps(dict(scope='synthetic only; not actual dataset engineering',checks=checks),indent=2),'utf-8');print(json.dumps(checks))
