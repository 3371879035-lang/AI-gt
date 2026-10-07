"""Synthetic shared-decoder mechanism checks, no fit_predict or optimizer."""
from pathlib import Path
import copy
import hashlib
import importlib.util
import json
import tempfile
import types
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from common_hidden_decoder import DecoderNet,CompleteDecoderModel,build_basis,warm_readout,DEFAULTS

HERE=Path(__file__).resolve().parent
NAMES=['air_volume','cold_air_press','hot_air_press','oxygen','hot_air_temp','coal_rate',
 'humidity','gas_rate','furnace_top_press','upper_press_diff','lower_press_diff','total_press_diff',
 'air_press_ratio','furnace_top_temp_avg','air_speed','furnace_throat_temp','pig','all_quality',
 'consumption','fuel_rate','coke_rate','spout_no']

def run():
    torch.set_num_threads(1);rng=np.random.default_rng(973);x=rng.normal(size=(80,22));x[:,-1]=rng.integers(1,3,len(x));query=x[:12]+.1
    source='''import numpy as np
import torch
from torch import nn
def validate_recipe(p):return p
def _model(width,y,cols,p,seed):
 torch.manual_seed(seed)
 class Network(nn.Module):
  def __init__(self):
   super().__init__();self.backbone=nn.Sequential(nn.Linear(width,10),nn.Tanh());self.median_head=nn.Linear(10,1);self.register_buffer('log_center',torch.tensor([4.8]))
  def forward(self,x):return (self.log_center+self.median_head(self.backbone(x))).exp()
 return Network()
'''
    scope=types.ModuleType('synthetic_hidden_fixture');exec(source,scope.__dict__);checkpoints=[]
    for i in range(3):
        recipe=dict(input_features=NAMES[:6],mode='median_mae');net=scope._model(6,np.ones((2,2)),[1],recipe,21+i)
        checkpoints.append(dict(recipe=recipe,seed=21+i,cols=[1],state_dict=net.state_dict(),center=x[:,:6].mean(0).tolist(),scale=x[:,:6].std(0).tolist()))
    sources=[source]*3;target=np.sin(x[:,0])+.2*x[:,1];passed=[]
    jointnet=DecoderNet(checkpoints,sources,NAMES,'joint_hidden')
    with threadpool_limits(limits=1):basis,features=build_basis(jointnet,jointnet.inputs(x),target,8,912);beta,trace=warm_readout(features,target,8)
    decoder_state=dict(weight=torch.tensor(beta[None,1:],dtype=torch.float32),bias=torch.tensor(beta[:1],dtype=torch.float32))
    def make(arm):return CompleteDecoderModel({**DEFAULTS,'arm':arm,'required_expert_count':3},NAMES,checkpoints,sources,[],copy.deepcopy(basis),120.,15.,1.,decoder_state)
    joint=make('joint_hidden');frozen=make('frozen_hidden');parent=np.c_[np.full(len(query),520.),np.full(len(query),1.)]
    p=joint.predict(query,parent)
    assert np.array_equal(p,frozen.predict(query,parent))
    passed.append('frozen_and_joint_hidden_have_identical_fitted_common_decoder_initialization')
    with torch.no_grad():
        for expert in joint.net.experts:
            for parameter in expert.median_head.parameters():parameter.add_(30.)
            expert.log_center.add_(3.)
    assert np.array_equal(p,joint.predict(query,parent))
    passed.append('old_median_head_and_log_center_perturbation_cannot_change_hidden_decoder_output')
    parent2=parent.copy();parent2[:,1]=1e8
    assert np.array_equal(joint.predict(query,parent),joint.predict(query,parent2))
    assert np.array_equal(joint.predict(query,parent)[:,0],parent[:,0])
    passed.append('old_parent_Time_path_removed_and_matching_Iron_retained')
    predicted=120.+15.*joint.net(joint.net.inputs(x));truth=torch.tensor(120.+15.*target,dtype=torch.float32)
    (abs(predicted-truth).mean()/120.).backward()
    assert all(all(parameter.grad is not None and torch.isfinite(parameter.grad).all() and parameter.grad.abs().sum()>0 for parameter in expert.backbone.parameters()) for expert in joint.net.experts)
    assert all(parameter.grad is None for expert in joint.net.experts for parameter in expert.median_head.parameters())
    passed.append('direct_physical_target_L1_gradient_reaches_every_body_parameter_and_no_old_median_head')
    centers=[v.copy() for v in joint.basis['group_center']];joint.predict(query*1.1,parent)
    assert all(np.array_equal(a,b) for a,b in zip(centers,joint.basis['group_center']))
    passed.append('query_cannot_update_fit_supervised_basis_or_hidden_statistics')
    assert all(v['objective_after']<=v['objective_before']+1e-10 for v in trace)
    for projection in basis['projection']:
        assert np.max(abs(projection[:,0]@projection[:,1:]))<1e-7
    passed.append('fit_only_protected_target_axis_and_residual_basis_are_orthogonal_with_LAD_warmstart_descent')
    with tempfile.TemporaryDirectory(dir=HERE) as td:
        path=Path(td)/'model.pt';joint.save(path)
        assert np.array_equal(joint.predict(query,parent),CompleteDecoderModel.load(path).predict(query,parent))
    passed.append('bitwise_save_load')
    spec=importlib.util.spec_from_file_location('isolated_structural_model',HERE/'common_hidden_decoder.py');isolated=importlib.util.module_from_spec(spec);spec.loader.exec_module(isolated)
    other=isolated.CompleteDecoderModel(frozen.config,NAMES,checkpoints,sources,[],basis,120.,15.,1.,decoder_state)
    with tempfile.TemporaryDirectory(dir=HERE) as td:
        path=Path(td)/'model.pt';other.save(path)
        assert np.array_equal(other.predict(query,parent),isolated.CompleteDecoderModel.load(path).predict(query,parent))
    passed.append('unregistered_worker_module_serializes_without_custom_pickle_class')
    scalar=DecoderNet(checkpoints,sources,NAMES,'scalar_only')
    original=scalar.raw_groups(scalar.inputs(query))[0].detach().clone()
    with torch.no_grad():scalar.experts[0].median_head.bias.add_(.1)
    assert not torch.equal(original,scalar.raw_groups(scalar.inputs(query))[0])
    passed.append('scalar_information_control_reaches_old_head_while_hidden_arms_do_not')
    report=dict(status='PASS',checks=passed,count=len(passed),synthetic_only=True,
      fit_predict_never_called=True,optimizer_never_created=True,
      source_sha256=hashlib.sha256((HERE/'common_hidden_decoder.py').read_bytes()).hexdigest())
    (HERE/'DECODER_TEST_REPORT.json').write_text(json.dumps(report,indent=2)+'\n','utf-8');print(json.dumps(report,indent=2))

if __name__=='__main__':run()
