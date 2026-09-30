import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parents[1]))
import numpy as np
import torch
from density_models import fit_predict,ConditionalDensity,DensityNet

def test_continuous_mixture_median_and_serialization(tmp_path):
    rng=np.random.default_rng(8);x=rng.normal(size=(36,4));p=np.tile([400.,110.],(36,1));y=p*np.exp(x[:,0,None]*.02)
    cfg={'origin':'parent','task_weights':[0,1],'max_epochs':4,'eval_every':1,'components':3}
    a=fit_predict(cfg,x[:24],y[:24],p[:24],x[24:],p[24:],list('abcd'),2,selected_settings={'epochs':4})
    assert np.array_equal(a['prediction'][:,0],p[24:,0])
    target=tmp_path/'model.pt';a['model'].save(target)
    assert np.array_equal(ConditionalDensity.load(target).predict(x[24:],p[24:]),a['prediction'])
    assert np.isfinite(a['prediction']).all()
    # Query batch statistics are never refit during inference.
    assert np.allclose(a['model'].predict(x[24:25],p[24:25]),a['prediction'][:1],atol=1e-5)
def test_symmetric_laplace_median():
    n=DensityNet(2,{'components':3});n.eval()
    with torch.no_grad():value=n.median(torch.zeros(4,2)).numpy()
    assert np.allclose(value,0,atol=1e-5)
    single=DensityNet(2,{'components':1});single.eval()
    with torch.no_grad():value=single.median(torch.zeros(4,2)).numpy()
    assert np.allclose(value,0,atol=1e-5)
