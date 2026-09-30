from pathlib import Path
import sys
import joblib
import numpy as np
import torch
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import denoising_models as dm


def data():
    rng=np.random.default_rng(208);x=rng.normal(size=(80,6));p=np.tile([110.,45.],(80,1))
    y=p.copy();y[:,1]*=np.exp(.025*x[:,0]+.01*rng.normal(size=len(x)))
    return x,y,p,['x'+str(i) for i in range(6)]


@pytest.mark.parametrize('body',['mlp','predictive_coding','group_attention_pc'])
def test_frozen_denoiser_query_independence_and_true_attention_module(tmp_path,body):
    x,y,p,names=data()
    cfg={'family':'conditional_denoising','body_family':body,'target_steps':4,'pc_steps':3,'dim':8,
         'feature_groups':{'a':[0,1],'b':[2,3],'c':[4,5]},'batch_size':16}
    fit=dm.fit_predict(cfg,x[:56],y[:56],p[:56],x[56:],p[56:],names,91,selected_settings={'enabled':True,'epochs':3})
    model=fit['model'];before=model.predict(x[56:],p[56:])
    joined=model.predict(np.vstack([x[56:],np.full((1,6),33.)]),np.vstack([p[56:],p[:1]]))
    assert np.allclose(before,joined[:24],rtol=0,atol=1e-5)
    assert np.array_equal(before[:,0],p[56:,0])
    assert np.array_equal(model.predict_with_steps(x[56:],p[56:],0),p[56:])
    if body!='mlp':assert isinstance(model.network.group_attention,torch.nn.Identity)==(body=='predictive_coding')
    assert all('selection_wmape' not in row for row in fit['curves'])
    path=tmp_path/'denoiser.joblib';joblib.dump(model,path)
    assert np.array_equal(before,joblib.load(path).predict(x[56:],p[56:]))


def test_zero_init_and_zero_epoch_refit_preserve_parent_without_query_targets():
    x,y,p,names=data();cfg={'family':'conditional_denoising','body_family':'mlp','target_steps':4}
    model=dm.ConditionalErrorDenoiser(cfg,names,8);model.initialize(x[:56],y[:56],p[:56])
    assert np.array_equal(model.predict(x[56:],p[56:]),p[56:])
    fit=dm.fit_predict(cfg,x[:56],y[:56],p[:56],x[56:],p[56:],names,8,selected_settings={'enabled':False,'epochs':0})
    other=dm.fit_predict(cfg,x[:56],y[:56],p[:56],x[56:],p[56:],names,8,selection_y=y[56:]*50,selected_settings={'enabled':False,'epochs':0})
    assert fit['curves']==[] and np.array_equal(fit['prediction'],other['prediction'])


def test_context_only_ablation_masks_observed_features_during_fit_and_query():
    x,y,p,names=data();cfg={'family':'conditional_denoising','body_family':'mlp','context_only':True}
    f=dm.fit_predict(cfg,x[:56],y[:56],p[:56],x[56:],p[56:],names,9,selected_settings={'enabled':True,'epochs':3})
    assert np.array_equal(f['prediction'],f['model'].predict(x[56:]+50,p[56:]))
