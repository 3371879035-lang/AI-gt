"""Differentiation of the actual six official-FIT product expert models."""
import importlib.util
from pathlib import Path
import numpy as np
import torch
from evidence import sha,read
def derive(models,source,x,names,expected=None):
    spec=importlib.util.spec_from_file_location('_full_export_product_jacobian',Path(source)/'source/product/distribution.py')
    dist=importlib.util.module_from_spec(spec);spec.loader.exec_module(dist)
    manifest=read(Path(models)/'ARTIFACT_MANIFEST.json');grads=[];preds=[]
    for seed in (260927,260928,260931,260932,260933,260934):
        path=Path(models)/f'expert_{seed}.pt'
        if sha(path)!=manifest['models'][path.name]:raise ValueError('Jacobian expert hash changed')
        z=torch.load(path,map_location='cpu',weights_only=True);p=dist.validate_recipe(z['recipe'])
        net=dist._model(len(p['input_features']),np.ones((2,2)),z['cols'],p,z['seed']);net.load_state_dict(z['state_dict']);net.eval()
        positions=[list(names).index(n) for n in p['input_features']];scale=np.array(z['scale']);a=(x[:,positions]-np.array(z['center']))/scale
        outputs=[];derivatives=[]
        for start in range(0,len(a),p['batch_size']):
            xx=torch.tensor(a[start:start+p['batch_size']],dtype=torch.float32,requires_grad=True);yy=net(xx)
            yy=yy[:,0,1] if yy.ndim==3 else yy[:,0]
            outputs.append(yy.detach().numpy());derivatives.append(torch.autograd.grad(yy.sum(),xx)[0].detach().numpy()/scale)
        expanded=np.zeros((len(x),len(names)));expanded[:,positions]=np.concatenate(derivatives);grads.append(expanded);preds.append(np.concatenate(outputs))
    predictions=np.array(preds,dtype=np.float64);drift=0. if expected is None else float(np.abs(predictions-expected).max())
    if drift>1e-4:raise ValueError('Jacobian forward replay mismatch: '+str(drift))
    result=np.mean(grads,axis=0)
    if not np.isfinite(result).all():raise ValueError('Nonfinite Jacobian')
    return result,drift
