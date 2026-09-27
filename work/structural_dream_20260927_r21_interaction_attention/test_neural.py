import importlib.util
from pathlib import Path
import pytest

def load():
    s=importlib.util.spec_from_file_location('_r21_test',Path(__file__).with_name('neural.py'))
    m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def test_projection_removes_all_additive_functions_and_preserves_pair():
    import torch
    from torch import nn
    class Function(nn.Module):
        def forward(self,x):return (torch.sin(x).sum(1)+3+x[:,0]*x[:,1])[:,None]
    m=load();x=torch.randn(13,4);model=m.project_interactions(Function(),4)
    assert torch.allclose(model(x)[:,0],x[:,0]*x[:,1],atol=3e-6)
    for j in range(4):
        z=torch.zeros_like(x);z[:,j]=x[:,j]
        assert torch.allclose(model(z),torch.zeros(13,1),atol=3e-6)

def test_attention_zero_init_and_nonzero_learning_gradient():
    import torch
    m=load();p=m.graph.validate_recipe(dict(graph_mode='learned'))
    base=m.graph._attention(4,p,123,[(0,1),(1,2),(2,3)])
    model=m.project_interactions(base,4);x=torch.randn(9,4)
    assert torch.equal(model(x),torch.zeros(9,1))
    model(x).sum().backward()
    assert base.head.weight.grad.abs().sum()>1e-8
    with torch.no_grad():base.head.weight.fill_(.02)
    assert torch.allclose(model(x.flip(0)).flip(0),model(x),atol=1e-6)

def test_recipe_rejects_unsupported_mutations():
    m=load()
    with pytest.raises(ValueError):m.validate_recipe(dict(target_scope='iron'))
    with pytest.raises(ValueError):m.validate_recipe(dict(test_labels=True))
