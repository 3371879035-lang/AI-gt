"""Actual rebuilt member HEAD JVP versus independent reverse-mode derivative."""
import os,sys
sys.dont_write_bytecode=True
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import json,pathlib
import numpy as np
import torch
from torch.func import functional_call
import parent_tangent as pt
from teacher_adapter import HERE,module,read
torch.set_num_threads(1)
outputs=[]
for ordinal,filename in [(0,'canonical_distribution.py'),(6,'pool_distribution.py')]:
    folder=HERE/'benchmark'/str(ordinal);source=module(filename)
    ck=torch.load(folder/'weights.pt',map_location='cpu',weights_only=True)
    p=source.validate_recipe(ck['recipe']);names=read(folder/'names.json')
    x=np.load(folder/'probe_X.npy')[:,[names.index(n) for n in p['input_features']]]
    x=torch.tensor((x-np.asarray(ck['center']))/np.asarray(ck['scale']),dtype=torch.float32)
    model=source._model(len(p['input_features']),np.ones((2,2)),[1],p,ck['seed']);model.load_state_dict(ck['state_dict']);model.eval()
    forward=pt.prepare_member_jvp(model,ordinal,'head',0)(x)
    names=pt.scope_names(model,'head');parameters=dict(model.named_parameters())
    directions={n:pt.direction(ordinal,n,parameters[n],0) for n in names}
    prediction=pt.median_time(model(x))
    reverse=[]
    for i in range(len(x)):
        derivatives=torch.autograd.grad(prediction[i],[parameters[n] for n in names],retain_graph=True)
        reverse.append(sum((g*directions[n]).sum() for n,g in zip(names,derivatives)))
    reverse=torch.stack(reverse).detach()
    assert torch.allclose(forward,reverse,rtol=1e-5,atol=1e-4)
    outputs.append(dict(ordinal=ordinal,actual_seed=ck['seed'],actual_physicalTime_HEAD_JVP_max_error=float(abs(forward-reverse).max()),physical_median_positive=bool((prediction>0).all())))
(HERE/'ACTUAL_MEMBER_JVP_REPORT.json').write_text(json.dumps(dict(status='TWO_ACTUAL_PHYSICAL_HEAD_JVP_PASS',members=outputs,complete_committee_replay=False,benefit_established=False),indent=2),'utf-8')
print(json.dumps(outputs))
