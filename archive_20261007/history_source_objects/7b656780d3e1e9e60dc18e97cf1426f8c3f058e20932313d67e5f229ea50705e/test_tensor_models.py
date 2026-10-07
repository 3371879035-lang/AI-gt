import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parents[1]))
import itertools
import numpy as np
import torch
from tensor_models import FactorNet,TensorInteraction,fit_predict
def test_distinct_third_order_exact():
    torch.manual_seed(4);m=FactorNet(5,{'rank':3,'degree':3});x=torch.randn(6,5);v=x[:,:,None]*m.factors[None,:,:]
    brute=sum(v[:,i]*v[:,j]*v[:,k] for i,j,k in itertools.combinations(range(5),3))
    assert torch.allclose(m.interactions(x),brute,atol=1e-7)
def test_tensor_reproduction_and_batch_independence(tmp_path):
    rng=np.random.default_rng(1);x=rng.normal(size=(30,5));p=np.tile([480.,125.],(30,1));y=p*np.exp(x[:,0,None]*.01)
    a=fit_predict({'degree':3,'origin':'parent','task_weights':[0,1]},x[:20],y[:20],p[:20],x[20:],p[20:],list('abcde'),3,selected_settings={'epochs':3})
    path=tmp_path/'m.pt';a['model'].save(path);m=TensorInteraction.load(path)
    assert np.array_equal(a['prediction'],m.predict(x[20:],p[20:]))
    assert np.array_equal(a['prediction'][:,0],p[20:,0])
    assert np.allclose(m.predict(x[20:21],p[20:21]),a['prediction'][:1],atol=1e-5)
