import importlib.util
import json
from pathlib import Path
import numpy as np
import pytest

s=importlib.util.spec_from_file_location('verification_test',Path(__file__).with_name('neural.py'))
n=importlib.util.module_from_spec(s);s.loader.exec_module(n)


def test_frozen_transfer_equals_explicit_components():
    p=json.loads((Path(__file__).parent.parent/'structural_dream_20260927_r08_honest/CANDIDATES.json').read_text('utf8'))[1]['recipe']
    p.update(verification_mode='fixed_transfer',residual_max_epochs=2,residual_min_epochs=1,residual_patience=1)
    p['main_recipe'].update(epochs=2,min_epochs=1,patience=1,eval_every=1)
    rng=np.random.default_rng(12);x=rng.normal(size=(150,10));y=np.exp(rng.normal(4,.1,size=(150,2)));xe=x[:3]
    names=p['main_recipe']['input_features']
    pred,m=n.fit_predict(p,x,y,xe,seed=4,feature_names=names)
    q={k:v for k,v in p.items() if k!='verification_mode'}
    paired,pm=n.honest.fit_predict(q,x,y,xe,seed=4,feature_names=names)
    expected=n.composition.transfer(m['current_main_predictions'],paired,pm['main_eval_predictions'])
    np.testing.assert_array_equal(pred,expected)
    p['verification_mode']='control';main,_=n.fit_predict(p,x,y,xe,seed=4,feature_names=names)
    np.testing.assert_array_equal(main,m['current_main_predictions'])


def test_reject_weight_search():
    with pytest.raises(ValueError):n.validate_recipe({'verification_mode':'best_weight'})
