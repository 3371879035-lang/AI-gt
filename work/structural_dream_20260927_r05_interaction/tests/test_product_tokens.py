import importlib.util
from pathlib import Path
import numpy as np
import pytest
import torch

ROOT=Path(__file__).parents[1]
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
n=load('token_new',ROOT/'neural.py')
old=load('token_control',ROOT.parent/'structural_dream_20260927_r04/neural.py')
def recipe(representation='product_tokens'):
    return dict(family='additive_neural',target_scope='time',target='log',input_features=['a','b','c'],pair_names=[['a','b']],
        pair_mode='product_augmented',width=8,depth=2,dropout=0.,batch_size=64,
        additive_attention=True,attention_width=8,attention_depth=1,attention_graph='declared_pairs',attention_pooling='token_norm',
        attention_representation=representation,main_warmup_epochs=4,freeze_main_after_warmup=False,
        max_epochs=5,min_epochs=3,patience=3)
def data():
    rng=np.random.default_rng(72);x=rng.normal(size=(70,3));e=rng.normal(size=(8,3));y=np.exp(np.c_[5+.1*x[:,2],4+.05*x[:,0]*x[:,1]])
    return x,y,e

def build(rep):
    p=n.validate_recipe(recipe(rep));p.update(_pair_indices=[(0,1)],_input_indices=[0,1,2],_attention_product_mean=[.25],_attention_product_scale=[2.])
    torch.manual_seed(12);return n._build_net(3,p),p

def test_raw_control_exact_reproduction():
    x,y,e=data();p=recipe('raw');po=dict(p);del po['attention_representation']
    a,ma=n.fit_predict(p,x,y,e,seed=12,feature_names=['a','b','c'])
    b,mb=old.fit_predict(po,x,y,e,seed=12,feature_names=['a','b','c'])
    np.testing.assert_array_equal(a,b)
    assert ma['inner']['curve']==mb['inner']['curve']
    assert ma['main_state_after_training']==mb['main_state_after_training']

def test_main_initialization_and_zero_residual_preserved():
    raw,_=build('raw');token,_=build('product_tokens')
    for name,value in raw.main.state_dict().items():torch.testing.assert_close(value,token.main.state_dict()[name],atol=0,rtol=0)
    x=torch.tensor(data()[0],dtype=torch.float32)
    torch.testing.assert_close(token.attention(token.attention_input(x)),torch.zeros((len(x),2)),rtol=0,atol=0)
    with torch.no_grad():raw.main.head_weight.fill_(.1);token.main.head_weight.fill_(.1)
    torch.testing.assert_close(raw(x),token(x),rtol=0,atol=0)
    token(x).sum().backward()
    assert token.attention.head.weight.grad.abs().sum()>0

def test_tokens_have_declared_values_and_component_isolation():
    model,p=build('product_tokens');model.eval()
    x=torch.tensor([[2.,3.,1.],[-1.,4.,2.]])
    transformed=model.attention_input(x)
    torch.testing.assert_close(transformed[:,:3],x,atol=0,rtol=0)
    torch.testing.assert_close(transformed[:,3],(x[:,0]*x[:,1]-.25)/2.)
    forbidden,meta=n._attention_graph(4,p)
    assert meta['attention_product_links']==[{'token':3,'sources':[0,1]}]
    assert not forbidden[3,0] and not forbidden[3,1] and forbidden[3,2]
    with torch.no_grad():
        before=model.attention.encode_tokens(transformed)
        altered=transformed.clone();altered[:,3]+=4.
        after=model.attention.encode_tokens(altered)
    torch.testing.assert_close(before[:,2],after[:,2],atol=0,rtol=0)
    assert not torch.equal(before[:,0],after[:,0])

def test_outer_inputs_cannot_change_stopping_weights_or_product_statistics():
    x,y,e=data();a,ma=n.fit_predict(recipe(),x,y,e,seed=12,feature_names=['a','b','c'])
    b,mb=n.fit_predict(recipe(),x,y,np.vstack([e,e*100]),seed=12,feature_names=['a','b','c'])
    np.testing.assert_allclose(a,b[:len(e)],rtol=1e-7,atol=1e-7)
    np.testing.assert_array_equal(ma['train_predictions'],mb['train_predictions'])
    assert ma['inner']==mb['inner']
    assert ma['pair_tokens']==mb['pair_tokens']
    assert ma['main_state_after_training']==mb['main_state_after_training']
    assert ma['pair_tokens']['fit_rows']==len(x)
    assert ma['inner']['pair_tokens']['fit_rows']==len(ma['inner_train_indices'])
    z=n.Preprocess().fit(x).transform(x)
    np.testing.assert_allclose(ma['pair_tokens']['mean'],(z[:,0]*z[:,1]).mean(),rtol=1e-6)
    assert ma['attention_input_dimensions']==4 and ma['network_input_dimensions']==3

def test_attention_tokens_do_not_change_main_warmup():
    x,y,e=data();_,ma=n.fit_predict(recipe(),x,y,e,seed=12,feature_names=['a','b','c'])
    _,mb=n.fit_predict(recipe('raw'),x,y,e,seed=12,feature_names=['a','b','c'])
    assert ma['main_state_after_warmup']==mb['main_state_after_warmup']
    assert ma['warmup_curve']==mb['warmup_curve']
    np.testing.assert_array_equal(ma['main_eval_predictions'],mb['main_eval_predictions'])
    assert ma['inner']['warmup_curve']==mb['inner']['warmup_curve']

@pytest.mark.parametrize('override',[{'additive_attention':False},{'pair_names':None},{'attention_graph':'full'}])
def test_product_tokens_require_supported_contract(override):
    with pytest.raises(ValueError):n.validate_recipe(dict(recipe(),**override))
