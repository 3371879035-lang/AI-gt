import sys,pathlib,importlib
import numpy as np,pandas as pd,pytest
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'src'))
from learnerclean import FEATURES

def mod():
    assert importlib.util.find_spec('models') is not None,'models implementation absent'
    return importlib.import_module('models')

def data(n=50):
    r=np.random.default_rng(11);x=pd.DataFrame(r.uniform(2,10,(n,21)),columns=FEATURES);x['spout_no']=r.integers(1,3,n)
    y=np.c_[500+5*x.oxygen+r.normal(0,1,n),100+2*x.total_press_diff+r.normal(0,.2,n)]
    return x,y

@pytest.mark.parametrize('view',['raw','structure','physics','structphysics','pc_dual','pc_latent','pc_physics'])
def test_views_preserve_input(view):
    m=mod();x,y=data();snap=x.copy(deep=True);v=m.Views().fit(x)
    arr=v.get(x,view)
    assert arr.shape[0]==len(x) and np.isfinite(arr).all()
    pd.testing.assert_frame_equal(x,snap)
    np.testing.assert_allclose(v.get(x.iloc[:2],view),arr[:2],atol=1e-8)

@pytest.mark.parametrize('key',['median','B1_old','B4_old','ridge','poly2','spline5','cat4_raw','cat4_physics','cat4_pc_dual','lgb_l2','xgb_l2','extra','mlp_raw','attention_raw'])
def test_smoke_model(key):
    m=mod();x,y=data();v=m.Views().fit(x);model=m.Model(key,seed=7,small=True).fit(x,y,v)
    p=model.predict(x.iloc[:3],v)
    assert p.shape==(3,2) and np.isfinite(p).all()
    np.testing.assert_allclose(model.predict(x.iloc[:1],v),p[:1],atol=1e-4)

def test_blend():
    m=mod();y=np.arange(8.).reshape(4,2)+10
    ps={'a':y+1,'b':y-1};r=m.choose_blend(y,ps)
    p=m.apply_blend(ps,r)
    assert np.max(np.abs(p-y))<1e-4
    for t in r:assert sum(t.values())==pytest.approx(1) and min(t.values())>=0
