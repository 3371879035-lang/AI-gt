import importlib.util
from pathlib import Path
import numpy as np
import torch

spec=importlib.util.spec_from_file_location('r01_interaction',Path(__file__).resolve().parents[1]/'interaction.py')
model=importlib.util.module_from_spec(spec)
spec.loader.exec_module(model)


def recipe(mode):
    p=model.validate_recipe(dict(family='additive_neural',additive_attention=True,
        width=8,depth=1,attention_width=8,attention_depth=1,
        attention_graph='declared_pairs',attention_pooling='token_norm',
        pair_names=[['a','b']],dropout=0.,main_pair_effects=True,
        interaction_centering=mode,max_epochs=3,min_epochs=1,patience=2,
        main_warmup_epochs=3,freeze_main_after_warmup=True,batch_size=16))
    return p


def prepared(mode):
    p=recipe(mode)
    p.update(_input_indices=[0,1,2],_network_names=['a','b','c'],_pair_indices=[(0,1)])
    return p


def fixture():
    rng=np.random.default_rng(11)
    x=rng.normal(size=(48,3))
    y=np.column_stack([300+7*x[:,0],100+5*x[:,1]+3*x[:,0]*x[:,1]])
    return x,y,rng.normal(size=(7,3))


def test_mode_switch_preserves_every_initialized_parameter_and_pair_channels():
    torch.manual_seed(71)
    raw=model._build_net(3,prepared('off'))
    torch.manual_seed(71)
    centered=model._build_net(3,prepared('anchored_mean'))
    assert raw.main.pairs==centered.main.pairs==[(0,1)]
    assert raw.main.channels==centered.main.channels==4
    for (ka,va),(kb,vb) in zip(raw.named_parameters(),centered.named_parameters()):
        assert ka==kb
        torch.testing.assert_close(va,vb,rtol=0,atol=0)


def test_warmup_predictions_match_exactly_and_both_corrections_train(monkeypatch):
    torch.set_num_threads(1)
    x,y,xe=fixture()
    nets=[]
    original=model._build_net
    def capture(*args):
        net=original(*args)
        nets.append(net)
        return net
    monkeypatch.setattr(model,'_build_net',capture)
    records=[]
    for mode in ('off','anchored_mean'):
        initial,a=model._stage(x,y,xe,prepared(mode),71,['a','b','c'],np.arange(len(x)),fixed_epochs=0)
        pred,b=model._stage(x,y,xe,prepared(mode),71,['a','b','c'],np.arange(len(x)),fixed_epochs=2)
        np.testing.assert_array_equal(a['main_eval_predictions'],b['main_eval_predictions'])
        assert any(not torch.equal(v0,v1) for v0,v1 in zip(nets[-2].attention.parameters(),nets[-1].attention.parameters()))
        assert not np.allclose(initial,pred)
        for v0,v1 in zip(nets[-2].main.parameters(),nets[-1].main.parameters()):
            torch.testing.assert_close(v0,v1,rtol=0,atol=0)
            assert not v1.requires_grad
        records.append(b)
    np.testing.assert_array_equal(records[0]['main_eval_predictions'],records[1]['main_eval_predictions'])
    np.testing.assert_array_equal(records[0]['main_train_predictions'],records[1]['main_train_predictions'])
    assert records[0]['warmup_curve']==records[1]['warmup_curve']


def test_centered_pair_backbone_eval_perturbation_cannot_change_learning():
    x,y,xe=fixture()
    p=recipe('anchored_mean')
    _,a=model.fit_predict(p,x,y,xe,seed=13,feature_names=['a','b','c'])
    _,b=model.fit_predict(p,x,y,xe*100,seed=13,feature_names=['a','b','c'])
    assert a['inner']==b['inner']
    np.testing.assert_array_equal(a['train_predictions'],b['train_predictions'])
    np.testing.assert_array_equal(a['main_train_predictions'],b['main_train_predictions'])
    assert a['main_pair_effects'] is True
    assert 'No global orthogonality' in a['interaction_decomposition_scope']
