from pathlib import Path
import hashlib,json
import numpy as np
import torch
from local_vicinal import Prep,partners,augment,fit_predict,DEFAULTS,Model
here=Path(__file__).parent;root=here.parents[1]
torch.set_num_threads(1)
rng=np.random.default_rng(17);x=rng.normal(size=(20,22));x[:,-1]=np.arange(20)%2
names=['f'+str(i) for i in range(21)]+['spout_no'];y=np.ones((20,2))*30;y[:,1]+=x[:,0];parent=np.ones((20,2))*29
p=Prep(x,names);pair=partners(x,p);vx,vy,vp=augment(x,y,parent,pair,True,np.zeros(20,bool))
checks={'same_spout_only':bool(np.array_equal(vx[:,-1],x[:,-1])),
 'nonself_when_support_exists':bool(np.all(pair!=np.arange(20))),
 'auxiliary_residual_is_endpoint_average':bool(np.allclose(vy-vp,.5*((y-parent)+(y-parent)[pair]))),
 'pair_target_independent':bool(np.array_equal(pair,partners(x,p))),
 'deterministic_ties':bool(np.array_equal(partners(x,p),partners(x,p)))}
for arm in ('midpoint','endpoint'):
 z=fit_predict({'arm':arm},x,y,parent,x[:3],parent[:3],names,2026100301,selected_settings={**DEFAULTS,'arm':arm,'epochs':2})
 checkpoint=here/('synthetic_'+arm+'.pt');z['model'].save(checkpoint)
 checks[arm+'_cold_exact']=bool(np.array_equal(Model.load(checkpoint).predict(x[:3],parent[:3]),z['prediction']))
 checks[arm+'_Iron_exact_parent']=bool(np.array_equal(z['prediction'][:,0],parent[:3,0]))
 checks[arm+'_explicit_loss_split']=z['curves'][-1]['endpoint_empirical_physical_L1'] is not None and z['curves'][-1]['auxiliary_residual_consistency'] is not None
 z0=fit_predict({'arm':arm},x,y,parent,x[:3],parent[:3],names,2026100301,selected_settings={**DEFAULTS,'arm':arm,'epochs':0})
 checks[arm+'_zero_exact']=bool(np.array_equal(z0['prediction'],parent[:3]))
assert all(checks.values()),checks
(here/'SYNTHETIC_CONTRACT_RESULTS.json').write_text(json.dumps({'status':'PASS','checks':checks,'real_training_started':False},indent=2),encoding='utf-8')
