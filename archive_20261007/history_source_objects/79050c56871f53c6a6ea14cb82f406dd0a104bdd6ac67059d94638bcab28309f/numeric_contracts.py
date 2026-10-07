"""Target-free finite differences on fixed served/pretext functions, no fits."""
import numpy as np,torch
def check_served(model,x):
    tx=torch.from_numpy(model.prep.transform(x));model.net.eval();bias=model.net.time.bias
    with torch.no_grad():raw=model.center+model.scale*model.net(tx);active=(raw>.01).nonzero().flatten()
    if not len(active):raise ValueError('no unclamped FD row')
    row=int(active[0]);analytic=model.scale;old=float(bias[0].detach());h=.01
    with torch.no_grad():bias[0]=old+h
    plus=model.raw_predict(x)[row]
    with torch.no_grad():bias[0]=old-h
    minus=model.raw_predict(x)[row]
    with torch.no_grad():bias[0]=old
    finite=(plus-minus)/(2*h);error=abs(finite-analytic);tolerance=.002+abs(analytic)*2e-4
    if error>tolerance:raise ValueError('served head FD')
    return dict(kind='served physical Time min headbias',analytic=analytic,finite_difference=finite,error=error,tolerance=tolerance,query_targets=False)
def check_pretext(module,model,x):
    # Current frozen function, not a claim to differentiate the training map.
    z=model.prep.transform(x);corrupted,labels,_=module.corrupt(z,np.random.default_rng(317));tx=torch.from_numpy(corrupted);truth=torch.from_numpy(z);target=torch.from_numpy(labels);model.net.zero_grad(set_to_none=True);loss,mask,_,_=module.reconstruction(model.net,tx,truth,target);mg=torch.autograd.grad(mask,tuple(model.net.encoder.parameters()),retain_graph=True);mask_gradient_norm=float(torch.sqrt(sum(g.square().sum() for g in mg)));loss.backward();param=model.net.encoder[0].weight;idx=np.unravel_index(int(param.grad.abs().argmax()),tuple(param.shape));analytic=float(param.grad[idx]);old=float(param[idx].detach());h=.01
    with torch.no_grad():param[idx]=old+h
    plus=float(module.reconstruction(model.net,tx,truth,target)[0].detach())
    with torch.no_grad():param[idx]=old-h
    minus=float(module.reconstruction(model.net,tx,truth,target)[0].detach())
    with torch.no_grad():param[idx]=old
    finite=(plus-minus)/(2*h);error=abs(finite-analytic);model.net.zero_grad(set_to_none=True);tolerance=.001+abs(analytic)*.02
    if error>tolerance:raise ValueError('pretext encoder FD')
    return dict(kind='fixed encoder BCE+reconstruction',analytic=analytic,finite_difference=finite,error=error,tolerance=tolerance,mask_only_encoder_gradient_norm=mask_gradient_norm,targets_used=False,training_map_derivative_claimed=False)
