from pathlib import Path
import sys
import joblib
import numpy as np
import torch
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import ordinal_models as om


def data():
    rng=np.random.default_rng(131);x=rng.normal(size=(96,6));p=np.tile([100.,40.],(96,1))
    y=p.copy();y[:,1]*=np.exp(.025*x[:,0]+.01*rng.normal(size=len(x)))
    return x,y,p,['f'+str(i) for i in range(6)]


def test_ordinal_cdf_loss_and_median_use_ordered_fit_bins():
    grid=om.OrdinalGrid().fit(np.linspace(-.05,.05,101))
    probabilities=np.tile(grid.initial_prob,(4,1))
    # Empirical bin ties and half-count smoothing shift the interpolated
    # median by less than one sample spacing; they do not enforce zero.
    assert np.allclose(grid.median(probabilities),0.,atol=.001)
    logits=torch.randn(4,8,requires_grad=True);bins=torch.tensor([0,2,5,7])
    loss=om.ordinal_loss(logits,bins,'cdf_rps');loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
    assert np.all(np.diff(probabilities.cumsum(1),axis=1)>=0)
    with pytest.raises(ValueError):grid.median(probabilities*2)


@pytest.mark.parametrize('body',['predictive_coding','group_attention_pc','mlp'])
def test_ordinal_query_invariance_saved_model_and_no_refit_selection_labels(tmp_path,body):
    x,y,p,names=data()
    cfg={'family':'ordinal_residual','body_family':body,'ordinal_objective':'cdf_rps','target_index':1,
         'feature_groups':{'one':[0,1],'two':[2,3],'three':[4,5]},'dim':8,'pc_steps':3,'batch_size':32}
    fit=om.fit_predict(cfg,x[:64],y[:64],p[:64],x[64:],p[64:],names,8,
        selected_settings={'enabled':True,'epochs':3})
    model=fit['model'];before=model.predict(x[64:],p[64:]);cuts=model.grid.cuts.copy()
    if body!='mlp':
        assert isinstance(model.network.body.group_attention,torch.nn.Identity)==(body=='predictive_coding')
    joined=model.predict(np.vstack([x[64:],np.full((2,6),999.)]),np.vstack([p[64:],p[:2]]))
    assert np.allclose(before,joined[:32],rtol=0,atol=1e-5)
    assert np.array_equal(cuts,model.grid.cuts)
    assert np.array_equal(before[:,0],p[64:,0])
    path=tmp_path/'ordinal.joblib';joblib.dump(model,path)
    assert np.array_equal(before,joblib.load(path).predict(x[64:],p[64:]))
    assert all('selection_wmape' not in row for row in fit['curves'])


def test_zero_epoch_refit_is_exact_parent_and_ignores_query_labels():
    x,y,p,names=data();cfg={'family':'ordinal_residual','body_family':'mlp'}
    fit=om.fit_predict(cfg,x[:64],y[:64],p[:64],x[64:],p[64:],names,9,
        selected_settings={'enabled':False,'epochs':0})
    assert np.array_equal(fit['prediction'],p[64:]) and fit['curves']==[]
    altered=om.fit_predict(cfg,x[:64],y[:64],p[:64],x[64:],p[64:],names,9,
        selection_y=y[64:]*10,selected_settings={'enabled':False,'epochs':0})
    assert np.array_equal(fit['prediction'],altered['prediction'])


def test_tree_distribution_serialization_and_inherited_other_target(tmp_path):
    x,y,p,names=data();cfg={'family':'ordinal_residual','body_family':'histogram','target_index':1}
    f=om.fit_predict(cfg,x[:64],y[:64],p[:64],x[64:],p[64:],names,9,selected_settings={'enabled':True,'epochs':120})
    model=f['model'];probs=model.probabilities(x[64:],p[64:])
    assert np.allclose(probs.sum(1),1.) and np.array_equal(f['prediction'][:,0],p[64:,0])
    path=tmp_path/'tree.joblib';joblib.dump(model,path)
    assert np.array_equal(f['prediction'],joblib.load(path).predict(x[64:],p[64:]))
