"""Only generated fixtures; never opens research dataset or checkpoints."""
import json
from pathlib import Path
import numpy as np
import torch
from power_algebra import Algebra,Prep,Model,fit_predict,DEFAULTS
from policy_v2 import decide

torch.set_num_threads(1)
checks={}
x=torch.tensor([[.4,.7]],dtype=torch.float64,requires_grad=True)
a=Algebra(2,'product',3).double();b=Algebra(2,'additive',3).double()
with torch.no_grad():a.raw.fill_(.8);b.raw.copy_(a.raw)
cross=torch.autograd.grad(torch.autograd.grad(a.features(x)[0,0],x,create_graph=True)[0][0,0],x)[0][0,1]
checks['product_nonzero_cross_partial']=bool(abs(float(cross))>1e-5)
checks['additive_separability']=bool(torch.allclose(b.features(torch.tensor([[.4,.7]],dtype=torch.float64)),b.features(torch.tensor([[.4,0.]],dtype=torch.float64))+b.features(torch.tensor([[0.,.7]],dtype=torch.float64))))
names=['f'+str(i) for i in range(21)]+['spout_no'];raw=np.arange(220,dtype=float).reshape(10,22);raw[:,-1]=np.arange(10)%2
prep=Prep(raw,names);state=json.dumps(prep.__dict__,default=lambda v:v.tolist(),sort_keys=True)
prep.transform(raw*100);checks['query_does_not_mutate_prep']=state==json.dumps(prep.__dict__,default=lambda v:v.tolist(),sort_keys=True)
n=Algebra(prep.transform(raw).shape[1],'product',3);m=Model({'arm':'product'},prep,1.,n);p=np.ones((10,2))*30
checks['epoch0_exact_W07_identity']=np.array_equal(m.predict(raw,p),p)
fixture=torch.randn(64,23,generator=torch.Generator().manual_seed(17))
for arm in ('product','additive'):
    net=Algebra(23,arm,3);net.normalize_from_fit(fixture);features=net.features(fixture)
    checks[arm+'_fit_channel_head_jacobian_rms_matched']=bool(torch.allclose(features.square().mean(0),torch.ones(32),atol=2e-6))
    before=(net.channel_center.clone(),net.channel_scale.clone());net.features(fixture*10)
    checks[arm+'_normalizer_frozen_under_query']=bool(torch.equal(before[0],net.channel_center) and torch.equal(before[1],net.channel_scale))
truth=p.copy();truth[:,1]+=np.sin(np.arange(10))
res=fit_predict({'arm':'product'},raw,truth,p,raw[:2],p[:2],names,3,selected_settings={**DEFAULTS,'epochs':2})
checks['synthetic_refit_uses_exact_frozen_epoch']=len(res['curves'])==3
checkpoint=Path(__file__).with_name('synthetic_model.pt');res['model'].save(checkpoint)
checks['cold_serving_replay_bitwise']=np.array_equal(Model.load(checkpoint).predict(raw[:2],p[:2]),res['prediction'])
obs=dict(prefix=[dict(id='old',family=str(i),feedback=dict(valid=True,family_complete=True,root_reviewed=True,parent_delta=-1.)) for i in range(8)],eligible=[dict(id='fresh',family='power',source_hashes=['abc'],hypotheses=['cross derivative'],source_gate_passed=True,independent_of_active=True,depth=0,ordinal=0)],active_families=['D1'],remaining_attempts=2)
checks['fresh_not_suppressed_by_global_negative_stop']=decide(obs)['select']==['fresh']
obs['prefix'].append(dict(id='D1partial',family='D1',feedback=dict(valid=True,family_complete=False,parent_delta=-999)))
checks['pending_partial_feedback_does_not_change_choice']=decide(obs)['select']==['fresh']
obs['eligible'][0]['source_gate_passed']=False
checks['unreviewed_source_never_dispatches']=decide(obs)['select']==[]
if not all(checks.values()):raise AssertionError(checks)
Path(__file__).with_name('SYNTHETIC_CONTRACT_RESULTS.json').write_text(json.dumps(dict(status='PASS',checks=checks,real_training_started=False),indent=2),encoding='utf-8')
print(json.dumps(checks))
