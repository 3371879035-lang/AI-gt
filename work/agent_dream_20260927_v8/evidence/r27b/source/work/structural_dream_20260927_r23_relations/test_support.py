import importlib.util
from pathlib import Path
import numpy as np
import torch

def load(path,name):
    assert path.is_file(),'support projection implementation absent'
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod

def support():return load(Path(__file__).with_name('support.py'),'r23_support_test')

class Interaction(torch.nn.Module):
    def __init__(self):
        super().__init__();self.w=torch.nn.Parameter(torch.tensor(1.3))
    def forward(self,x):return self.w*(x[:,0]*x[:,1]+.7*x[:,0]**2+2.)[:,None]

def test_anchor_low_order_additive_orthogonality_and_interaction_gradient():
    s=support();torch.manual_seed(13);anchor=torch.randn(128,3)
    base=Interaction();model=s.project_on_training_support(base,anchor,128)
    out=model(anchor);basis=s.support_basis(anchor.double())
    assert torch.max(torch.abs(basis.T@out.double())).item()<2e-4
    assert out.square().mean().item()>.05
    out.square().mean().backward()
    assert base.w.grad is not None and abs(base.w.grad.item())>.01
    assert not model.anchor_values.requires_grad

def test_query_batch_cannot_change_projection_and_anchors_only_take_training_prefix():
    s=support();torch.manual_seed(14);train=torch.randn(170,3)
    model=s.project_on_training_support(Interaction(),train,128)
    assert torch.equal(model.anchor_values,train[:128])
    query=torch.randn(5,3)
    assert torch.allclose(model(query),torch.cat([model(query[:2]),model(query[2:])]),atol=1e-6)
    assert torch.allclose(model(query),model(torch.cat([query,torch.randn(10,3)*50]))[:5],atol=1e-6)

def test_false_stage_exactly_matches_r14_control(monkeypatch):
    s=support();g=load(Path(__file__).parents[1]/'structural_dream_20260927_r14_graph/neural.py','r14_support_reference')
    class Main(torch.nn.Module):
        def __init__(self):super().__init__();self.register_buffer('bias',torch.tensor(5.))
        def forward(self,x):return torch.exp(self.bias+.01*x.sum(1,keepdim=True))
    def fit_main(x,y,p,seed,indices):
        model=Main()
        def infer(a):
            with torch.no_grad():return model(torch.tensor(a,dtype=torch.float32)).numpy()
        return model,infer,np.zeros(x.shape[1]),np.ones(x.shape[1]),dict(selected_epochs=0)
    def crossfit(x,y,p,seed,indices):return np.full((len(x),1),148.),[]
    for module in (s,g):
        monkeypatch.setattr(module,'_fit_main',fit_main)
        monkeypatch.setattr(module,'_crossfit_anchor',crossfit)
    p=g.validate_recipe(dict(graph_mode='declared',residual_max_epochs=2,residual_min_epochs=0))
    ps=s.validate_recipe(dict(p,support_projection=False))
    rng=np.random.default_rng(31);x=rng.normal(size=(40,10));q=rng.normal(size=(7,10))
    y=np.column_stack([np.full(40,500.),145.+x[:,0]*4])
    torch.set_num_threads(1)
    a,am=g._stage(x,y,q,p,91,np.arange(40),fixed_epochs=2)
    b,bm=s._stage(x,y,q,ps,91,np.arange(40),fixed_epochs=2)
    assert np.array_equal(a,b)
    assert am['residual_state_sha256']==bm['residual_state_sha256']
    assert am['residual_initial_parameter_sha256']==bm['residual_initial_parameter_sha256']

def test_recipe_rejects_nonboolean_projection_and_invalid_anchor_count():
    import pytest
    s=support()
    with pytest.raises(ValueError):s.validate_recipe(dict(support_projection=1))
    with pytest.raises(ValueError):s.validate_recipe(dict(anchor_count=True))
