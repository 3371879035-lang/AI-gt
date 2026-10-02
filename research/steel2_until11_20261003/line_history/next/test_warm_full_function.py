"""Synthetic function/gradient tests; no fitting or optimizer invocation."""
from pathlib import Path
import copy
import hashlib
import importlib.util
import json
import tempfile
import types
import numpy as np
import torch
from warm_full_function import DEFAULTS,FullFunctionModel,physical_loss,load_verified

ROOT=Path(__file__).resolve().parent
NAMES=['air_volume','cold_air_press','hot_air_press','oxygen','hot_air_temp','coal_rate',
 'humidity','gas_rate','furnace_top_press','upper_press_diff','lower_press_diff','total_press_diff',
 'air_press_ratio','furnace_top_temp_avg','air_speed','furnace_throat_temp','pig','all_quality',
 'consumption','fuel_rate','coke_rate','spout_no']

def synthetic_fixture():
    # This is a tiny synthetic source for interface checks, not an external model.
    source='''import numpy as np
import torch
from torch import nn
def validate_recipe(p):return p
def _model(width,y,cols,p,seed):
    torch.manual_seed(seed)
    class Network(nn.Module):
        def __init__(self):
            super().__init__();self.backbone=nn.Sequential(nn.Linear(width,8),nn.Tanh());self.median_head=nn.Linear(8,1);self.register_buffer('log_center',torch.tensor([4.8]))
        def forward(self,x):return (self.log_center+self.median_head(self.backbone(x))).exp()
    return Network()
'''
    rng=np.random.default_rng(814);x=rng.normal(size=(24,22));x[:,-1]=rng.integers(1,3,len(x));query=x[:4]+.1
    m=types.ModuleType('_tiny_synthetic_source');exec(source,m.__dict__);checkpoints=[]
    for i in range(3):
        p=dict(input_features=NAMES[:5],mode='median_mae');net=m._model(5,np.ones((2,2)),[1],p,30+i)
        checkpoints.append(dict(recipe=p,cols=[1],seed=30+i,state_dict=net.state_dict(),center=x[:,:5].mean(0).tolist(),scale=x[:,:5].std(0).tolist()))
    rawcenter=x[:,:21].mean(0);rawscale=x[:,:21].std(0);levels=np.unique(x[:,-1])
    c={**DEFAULTS,'required_expert_count':3,'max_epochs':5}
    def model(arm):return FullFunctionModel({**c,'arm':arm},NAMES,912,checkpoints,[source]*3,np.ones(3)/3,[],rawcenter,rawscale,levels,float(np.log(4.2)))
    return x,query,source,checkpoints,c,model

def run():
    torch.set_num_threads(1);x,query,source,checkpoints,c,make=synthetic_fixture();passed=[]
    body=make('body_control');message=make('message_time')
    a=body.time_and_rate(query)[0];b=message.time_and_rate(query)[0]
    assert np.array_equal(a,b)
    passed.append('message_zero_lifts_preserve_exact_original_subset_full_function')
    parent=np.column_stack((np.full(len(query),520.),np.full(len(query),.001)))
    prediction=message.predict(query,parent);parent2=parent.copy();parent2[:,1]=1e7
    assert np.array_equal(prediction,message.predict(query,parent2))
    assert np.array_equal(prediction[:,0],parent[:,0])
    passed.append('complete_Time_function_ignores_parent_Time_and_retains_matching_Iron')
    # Nonzero lift is a synthetic activation of the mechanism, not training.
    with torch.no_grad():
        for lift in message.net.lift:lift.weight.fill_(.002)
    inputs=message.net.inputs(x);raw=message.raw(x);t,r,_=message.net(inputs,raw,message.rate_center)
    truth=torch.tensor(np.column_stack((np.full(len(x),530.),np.full(len(x),128.))),dtype=torch.float64)
    physical_loss(t,r,truth,truth.mean(0),'message_time').backward()
    assert message.net.message.in_proj_weight.grad.abs().sum()>0
    assert message.net.raw_token.weight.grad.abs().sum()>0
    assert all(next(expert.backbone.parameters()).grad.abs().sum()>0 for expert in message.net.experts)
    passed.append('full_function_gradient_reaches_cross_attention_all_field_context_and_every_expert_body')
    detached=make('message_aux_detached');control=make('message_time')
    t1,r1,_=detached.net(detached.net.inputs(x),detached.raw(x),detached.rate_center)
    t2,r2,_=control.net(control.net.inputs(x),control.raw(x),control.rate_center)
    physical_loss(t1,r1,truth,truth.mean(0),'message_aux_detached').backward()
    physical_loss(t2,r2,truth,truth.mean(0),'message_time').backward()
    for e1,e2 in zip(detached.net.experts,control.net.experts):
        for p1,p2 in zip(e1.parameters(),e2.parameters()):
            if p1.grad is not None:assert torch.equal(p1.grad,p2.grad)
    passed.append('detached_auxiliary_does_not_change_Time_body_gradient')
    joint=make('message_joint');tj,rj,_=joint.net(joint.net.inputs(x),joint.raw(x),joint.rate_center)
    physical_loss(tj,rj,truth,truth.mean(0),'message_joint').backward()
    assert not torch.equal(next(joint.net.experts[0].parameters()).grad,next(control.net.experts[0].parameters()).grad)
    passed.append('joint_Iron_product_supervision_changes_Time_gradient')
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        path=Path(tmp)/'model.pt';message.save(path)
        assert np.array_equal(message.predict(query,parent),FullFunctionModel.load(path).predict(query,parent))
        # Audit exactly-bound synthetic fit rows and fail closed on wrong rows.
        td=Path(tmp);sourcepath=td/'source.py';sourcepath.write_text(source,'utf-8');sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();entries=[]
        for i,checkpoint in enumerate(checkpoints):
            weights=td/('weights'+str(i)+'.pt');torch.save(checkpoint,weights)
            metadata=td/('metadata'+str(i)+'.json');metadata.write_text(json.dumps(dict(fit_idx=list(range(24)),evaluation_labels_used=False,source_sha256=sha(sourcepath),weights_sha256=sha(weights))),'utf-8')
            entries.append(dict(member_id=str(i),checkpoint_path=str(weights),checkpoint_sha256=sha(weights),metadata_path=str(metadata),metadata_sha256=sha(metadata),source_path=str(sourcepath),source_sha256=sha(sourcepath),coefficient=1.))
        valid={**c,'warm_entries':entries,'fit_idx':list(range(24)),'query_idx':list(range(24,28))}
        assert len(load_verified(valid,x,query,NAMES)[0])==3
        broken={**valid,'fit_idx':list(reversed(range(24)))}
        try:load_verified(broken,x,query,NAMES);raise AssertionError('Wrong ordered rows accepted')
        except ValueError:pass
        broken={**valid,'required_expert_count':19}
        try:load_verified(broken,x,query,NAMES);raise AssertionError('Subset presented as19')
        except ValueError:pass
    passed.append('save_load_bitwise_and_exactrows_count_audit_fails_closed')
    spec=importlib.util.spec_from_file_location('isolated_structural_model',ROOT/'warm_full_function.py');isolated=importlib.util.module_from_spec(spec);spec.loader.exec_module(isolated)
    other=isolated.FullFunctionModel(message.config,NAMES,912,checkpoints,[source]*3,np.ones(3)/3,[],message.raw_center,message.raw_scale,message.levels,message.rate_center)
    with tempfile.TemporaryDirectory(dir=ROOT) as td:
        path=Path(td)/'isolated.pt';other.save(path)
        assert np.array_equal(other.predict(query,parent),isolated.FullFunctionModel.load(path).predict(query,parent))
    passed.append('worker_dynamic_module_without_registration_serializes_plain_state')
    report=dict(status='PASS',checks=passed,count=len(passed),synthetic_only=True,fit_predict_never_called=True,optimizer_never_created=True,source_sha256=hashlib.sha256((ROOT/'warm_full_function.py').read_bytes()).hexdigest())
    (ROOT/'NEXT_TEST_REPORT.json').write_text(json.dumps(report,indent=2)+'\n','utf-8');print(json.dumps(report,indent=2))

if __name__=='__main__':run()
