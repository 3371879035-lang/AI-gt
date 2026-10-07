import importlib.util
from pathlib import Path
import numpy as np
import pytest
import torch
ROOT=Path(__file__).parents[1]
def load(name,path):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
n=load('new',ROOT/'neural.py');old=load('old',ROOT.parent/'overnight_dream_20260927/neural.py')
def recipe(aug=False,freeze=True):
    return dict(family='additive_neural',target_scope='time',target='log',input_features=['a','b','c'],pair_names=[['a','b']],
        pair_mode='product_augmented' if aug else 'product',width=8,depth=2,dropout=0.,batch_size=64,
        additive_attention=True,attention_width=8,attention_depth=1,attention_graph='declared_pairs',attention_pooling='token_norm',
        main_warmup_epochs=4,freeze_main_after_warmup=freeze,max_epochs=5,min_epochs=3,patience=3)
def data():
    rng=np.random.default_rng(72);x=rng.normal(size=(70,3));e=rng.normal(size=(8,3));y=np.exp(np.c_[5+.1*x[:,2],4+.05*x[:,0]*x[:,1]])
    return x,y,e
def test_product_path_exactly_reproduces_original():
    x,y,e=data();a,ma=n.fit_predict(recipe(),x,y,e,seed=12,feature_names=['a','b','c']);b,mb=old.fit_predict(recipe(),x,y,e,seed=12,feature_names=['a','b','c'])
    np.testing.assert_array_equal(a,b);assert ma['inner']['curve']==mb['inner']['curve']
def test_augmented_preserves_initial_function_and_attention_rng():
    def build(aug):
        p=n.validate_recipe(recipe(aug));p.update(_pair_indices=[(0,1)],_input_indices=[0,1,2]);torch.manual_seed(5);return n._build_net(3,p)
    a,b=build(False),build(True)
    for key,value in a.state_dict().items():torch.testing.assert_close(value,b.state_dict()[key],rtol=0,atol=0)
    with torch.no_grad():a.main.head_weight.fill_(.1);b.main.head_weight.fill_(.1)
    x=torch.tensor(data()[0],dtype=torch.float32);torch.testing.assert_close(a(x),b(x),rtol=0,atol=0)
    b(x).sum().backward();assert b.main.coordinate_weight.grad.abs().sum()>0
@pytest.mark.parametrize('freeze',[False,True])
def test_outer_inputs_do_not_change_fit_or_stopping(freeze):
    x,y,e=data();a,ma=n.fit_predict(recipe(True,freeze),x,y,e,seed=12,feature_names=['a','b','c'])
    b,mb=n.fit_predict(recipe(True,freeze),x,y,np.vstack([e,e*100]),seed=12,feature_names=['a','b','c'])
    np.testing.assert_allclose(a,b[:len(e)],rtol=1e-7,atol=1e-7)
    np.testing.assert_array_equal(ma['train_predictions'],mb['train_predictions'])
    assert ma['inner']==mb['inner'] and not set(ma['inner_train_indices']) & set(ma['inner_stop_indices'])
    if freeze:
        assert ma['main_state_after_warmup']==ma['main_state_after_training']
        assert ma['inner']['main_state_after_warmup']==ma['inner']['main_state_after_training']
def test_joint_stage_can_update_main_weights():
    x,y,e=data();p=n.validate_recipe(recipe(True,False));p.update(_input_indices=[0,1,2],_network_names=['a','b','c'],_pair_indices=[(0,1)])
    _,m=n._stage(x,y,e,p,12,['a','b','c'],np.arange(len(x)),fixed_epochs=5)
    assert m['main_state_after_warmup']!=m['main_state_after_training']
def test_augmented_requires_named_pairs():
    with pytest.raises(ValueError):n.validate_recipe(dict(recipe(True),pair_names=None))

def test_complement_graph_keeps_self_and_excludes_original_edges():
    p=n.validate_recipe(dict(recipe(True),attention_graph='complement_pairs'))
    p.update(_pair_indices=[(0,1)],_input_indices=[0,1,2])
    mask,meta=n._attention_graph(3,p)
    assert not np.diag(mask).any() and mask[0,1] and mask[1,0]
    assert not mask[0,2] and not mask[1,2]
    assert meta['attention_allowed_off_diagonal_edges']==4
    with pytest.raises(ValueError):n.validate_recipe(dict(recipe(True),attention_graph='complement_pairs',attention_depth=2))

def test_complement_inference_does_not_change_training():
    x,y,e=data();p=dict(recipe(True),attention_graph='complement_pairs')
    a,ma=n.fit_predict(p,x,y,e,seed=12,feature_names=['a','b','c'])
    _,mb=n.fit_predict(p,x,y,e*30,seed=12,feature_names=['a','b','c'])
    np.testing.assert_array_equal(ma['train_predictions'],mb['train_predictions'])
    assert ma['inner']==mb['inner']
