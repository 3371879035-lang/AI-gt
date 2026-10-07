from pathlib import Path
import sys
import joblib
import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from paired_noise import denoise_targets
from control_variate_models import PairedComponent,ConditionalComponent
import parent_protocol as pp
import worker,models


def test_label_control_variate_reduces_shared_training_noise_and_disabled_is_exact():
    rng=np.random.default_rng(418);n=2000
    signal=np.column_stack([np.full(n,400.),np.full(n,100.)])
    common=rng.normal(0,.03,n);unique=rng.normal(0,.02,(n,2))
    y=signal*np.exp(common[:,None]+unique)
    adjusted,meta=denoise_targets(y,signal,1)
    assert np.std(np.log(adjusted[:,1]/signal[:,1]))<np.std(np.log(y[:,1]/signal[:,1]))
    assert np.array_equal(adjusted[:,0],y[:,0]) and meta['coefficient']>0
    disabled,_=denoise_targets(y,signal,1,False)
    assert np.array_equal(disabled,y)


@pytest.mark.parametrize('index',[0,1])
def test_control_component_matches_historical_function_and_denoised_reload(index,tmp_path):
    x,y,ids,names,protocol=pp.load_dataset();x,y=x[:100],y[:100]
    original=pp.fit_v16_reference(x[:75],y[:75]);parent=original.predict(x[75:])
    train_parent=original.predict(x[:75])
    control=PairedComponent({'family':'paired_component','target_index':index,'denoise':False},names.tolist()).fit(x[:75],y[:75],train_parent,lambda:None)
    np.testing.assert_allclose(control.predict(x[75:],parent),parent,rtol=1e-9,atol=1e-9)
    denoised=PairedComponent({'family':'paired_component','target_index':index,'denoise':True},names.tolist()).fit(x[:75],y[:75],train_parent,lambda:None)
    expected=denoised.predict(x[75:],parent)
    assert np.array_equal(expected[:,1-index],parent[:,1-index])
    path=tmp_path/'paired.joblib';joblib.dump(denoised,path)
    assert np.array_equal(joblib.load(path).predict(x[75:],parent),expected)
    np.testing.assert_allclose(expected,np.vstack([denoised.predict(x[i:i+1],parent[i-75:i-74]) for i in range(75,100)]),rtol=1e-9,atol=1e-9)


def test_teacher_denoising_fit_never_reads_selection_true_iron_for_noise_transform():
    rng=np.random.default_rng(418);x=rng.normal(size=(72,6));parent=np.tile([400.,100.],(72,1))
    y=parent*np.exp(rng.normal(0,.02,(72,1))+rng.normal(0,.01,(72,2)))
    cfg=dict(family='linear',paired_denoise=True,learning_role='direct_time',teacher_pretrain=True,
             max_distill_epochs=5,max_epochs=0,eval_every=5,evaluate_epoch_zero=True,task_weights=[0,1])
    one=worker.fit(models,cfg,812,x[:48],y[:48],parent[:48],x[48:],y[48:],parent[48:],ROOT)
    changed=y[48:].copy();changed[:,0]*=100
    two=worker.fit(models,cfg,812,x[:48],y[:48],parent[:48],x[48:],changed,parent[48:],ROOT)
    assert one['training_label_noise_transform']==two['training_label_noise_transform']
    assert np.array_equal(one['select_pred'],two['select_pred'])


@pytest.mark.parametrize('index',[0,1])
def test_predicted_context_only_and_disabled_control(index,tmp_path):
    x,y,_,names,_=pp.load_dataset();x,y=x[:120],y[:120]
    rng=np.random.default_rng(177)
    p=np.tile(y[:90].mean(0),(120,1))*np.exp(rng.normal(0,.05,(120,2)))
    model=ConditionalComponent({'family':'conditional_component','target_index':index},names.tolist()).fit(x[:90],y[:90],p[:90],lambda:None)
    expected=model.predict(x[90:],p[90:]);changed=p[90:].copy();changed[:,1-index]*=1.1
    assert not np.array_equal(expected[:,index],model.predict(x[90:],changed)[:,index])
    assert np.array_equal(expected[:,1-index],p[90:,1-index])
    path=tmp_path/'conditional.joblib';joblib.dump(model,path)
    assert np.array_equal(expected,joblib.load(path).predict(x[90:],p[90:]))
    off=ConditionalComponent({'family':'conditional_component','target_index':index,'context_enabled':False},names.tolist()).fit(x[:90],y[:90],p[:90],lambda:None)
    assert np.array_equal(off.predict(x[90:],p[90:])[:,index],off.predict(x[90:],changed)[:,index])
