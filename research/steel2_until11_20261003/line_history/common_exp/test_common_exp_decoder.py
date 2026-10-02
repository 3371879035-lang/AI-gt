"""Function/mask/serialization tests; synthetic data, no fit_predict training."""
from pathlib import Path
import copy,hashlib,importlib.util,json,tempfile,types
import numpy as np
import torch
import common_exp_decoder as mod

HERE=Path(__file__).resolve().parent
def run():
 torch.set_num_threads(1);rng=np.random.default_rng(827);x=rng.normal(size=(70,6));q=x[:11]+.13;names=[str(i) for i in range(6)]
 source='''import numpy as np
import torch
from torch import nn
def validate_recipe(p):return p
def _model(width,y,cols,p,seed):
 torch.manual_seed(seed)
 class Net(nn.Module):
  def __init__(self):
   super().__init__();self.backbone=nn.Sequential(nn.Linear(width,8),nn.Tanh());self.median_head=nn.Linear(8,1);self.register_buffer('log_center',torch.tensor([4.8]))
  def forward(self,x):return (self.log_center+self.median_head(self.backbone(x))).clamp(-25,25).exp()
 return Net()
'''
 scope=types.ModuleType('fixture_exp');exec(source,scope.__dict__);checkpoints=[]
 for i in range(3):
  recipe=dict(input_features=names,mode='median_mae');net=scope._model(6,None,[1],recipe,i+83)
  checkpoints.append(dict(recipe=recipe,seed=i+83,cols=[1],state_dict=net.state_dict(),center=x.mean(0),scale=x.std(0)))
 sources=[source]*3;coef=np.array([.2,.3,.5]);initial=mod.CommonExpNet(checkpoints,sources,names,coef,'cross_hidden')
 basis=mod.migrate_basis(initial,initial.inputs(x));passed=[]
 def make(arm):return mod.CommonExpModel({**mod.DEFAULTS,'arm':arm,'required_expert_count':3},names,checkpoints,sources,coef,[],copy.deepcopy(basis))
 cross=make('cross_hidden');diagonal=make('block_diagonal');frozen=make('frozen_function');parent=np.c_[np.full(len(q),550.),np.ones(len(q))]
 new=cross.predict(q,parent)[:,1];old=mod.original_function(cross.net,cross.net.inputs(q)).numpy()
 err=float(abs(new-old).max());assert err<1e-3
 assert np.array_equal(new,diagonal.predict(q,parent)[:,1]) and np.array_equal(new,frozen.predict(q,parent)[:,1])
 passed.append('all_arms_preserve_complete_original_nonlinear_function_at_identical_initialization_with_explicit_tolerance')
 before=cross.predict(q,parent)
 with torch.no_grad():
  for expert in cross.net.experts:
   expert.median_head.weight.add_(50.);expert.median_head.bias.add_(4.);expert.log_center.add_(2.)
 assert np.array_equal(before,cross.predict(q,parent))
 passed.append('migrated_common_decoder_no_longer_calls_old_heads_or_old_logcenter')
 features=cross.net.features(cross.net.inputs(x));truth=torch.tensor(120.+10.*np.sin(x[:,0]),dtype=torch.float64)
 abs(cross.net.forward_features(features)-truth).mean().backward()
 grad=cross.net.weight.grad;off=grad*(1-cross.net.diagonal_mask)
 assert torch.isfinite(grad).all() and all(off[i].abs().sum()>0 for i in range(3))
 assert all(p.grad is None and not p.requires_grad for e in cross.net.experts for p in e.parameters())
 passed.append('direct_physical_risk_has_immediate_cross_expert_hidden_to_each_logbranch_gradients_with_all_bodies_frozen')
 features=diagonal.net.features(diagonal.net.inputs(x));abs(diagonal.net.forward_features(features)-truth).mean().backward()
 assert ((diagonal.net.weight.grad*(1-diagonal.net.diagonal_mask))==0).all()
 with torch.no_grad():diagonal.net.weight.add_(.1)
 effective=diagonal.net.initial_weight+(diagonal.net.weight-diagonal.net.initial_weight)*diagonal.net.train_mask
 assert (effective*(1-diagonal.net.diagonal_mask)==0).all()
 passed.append('block_diagonal_control_algebraically_cannot_open_cross_hidden_paths')
 parent2=parent.copy();parent2[:,1]=1e9
 assert np.array_equal(cross.predict(q,parent),cross.predict(q,parent2)) and np.array_equal(cross.predict(q,parent)[:,0],parent[:,0])
 passed.append('complete_Time_has_no_parent_Time_or_delta_path_and_Iron_is_preserved')
 stats=cross.net.hidden_center.clone();cross.predict(q*4,parent)
 assert torch.equal(stats,cross.net.hidden_center)
 assert cross.net.features(cross.net.inputs(x)).shape[1]==24
 passed.append('uncompressed_hidden_statistics_fixed_to_fit_and_queries_never_update_basis')
 with tempfile.TemporaryDirectory(dir=HERE) as td:
  path=Path(td)/'model.pt';cross.save(path);loaded=mod.CommonExpModel.load(path)
  assert np.array_equal(cross.predict(q,parent),loaded.predict(q,parent))
 passed.append('save_load_prediction_bitwise_equal')
 spec=importlib.util.spec_from_file_location('unregistered_worker_exp',HERE/'common_exp_decoder.py');dynamic=importlib.util.module_from_spec(spec);spec.loader.exec_module(dynamic)
 dmodel=dynamic.CommonExpModel({**mod.DEFAULTS,'arm':'cross_hidden','required_expert_count':3},names,checkpoints,sources,coef,[],copy.deepcopy(basis))
 with tempfile.TemporaryDirectory(dir=HERE) as td:
  path=Path(td)/'model.pt';dmodel.save(path);loaded=dynamic.CommonExpModel.load(path)
  assert np.array_equal(dmodel.predict(q,parent),loaded.predict(q,parent))
 passed.append('unregistered_worker_dynamic_module_serialization_has_no_custom_pickle_class')
 for selection,settings in ((None,None),(np.ones((11,2)),dict(epochs=1))):
  try:mod.fit_predict({},x,np.ones((70,2)),np.ones((70,2)),q,parent,names,5,selection_y=selection,selected_settings=settings)
  except ValueError as error:assert 'XOR' in str(error)
  else:raise AssertionError('XOR boundary accepted')
 passed.append('selection_refit_XOR_rejects_invalid_protocol_before_loading_any_warm_weights')
 report=dict(status='PASS',passed=len(passed),run=len(passed),failures=[],checks=passed,synthetic_not_scientific_result=True,
  initial_function_max_absolute_error=err,init_tolerance=1e-3,source_sha256=hashlib.sha256((HERE/'common_exp_decoder.py').read_bytes()).hexdigest())
 (HERE/'COMMON_EXP_TEST_REPORT.json').write_text(json.dumps(report,indent=2)+'\n','utf-8');print(json.dumps(report,indent=2))
if __name__=='__main__':run()
