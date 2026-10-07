import sys,pathlib,importlib
import pytest,numpy as np
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'src'))
from test_models import data
from models import Views
@pytest.mark.parametrize('name',['spline_res3','spline_res4','spline_res_physics','spline_res_log','cat4_long','cat4_log_physics','cat4_log_structure','cat4_log_mae'])
def test_addon(name):
    assert importlib.util.find_spec('addon') is not None,'addon missing'
    from addon import AddModel
    x,y=data();v=Views().fit(x);m=AddModel(name,small=True).fit(x,y,v)
    p=m.predict(x.iloc[:3],v)
    assert p.shape==(3,2) and np.isfinite(p).all()
