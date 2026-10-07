"""Numerical primitive only. No official FIT has been loaded or model trained."""
import torch

def objective(phi,target,w,lam,delta):
    e=phi@w-target
    return torch.sqrt(e.square()+delta*delta).sum()/len(phi)+.5*lam*w.square().sum()

def solve(phi,target,lam=.01,delta=.01,tol=1e-9,maximum=100):
    """Strongly convex smoothed absolute loss, penalizing all coefficients."""
    phi,target=phi.double(),target.double()
    n,d=phi.shape
    if not lam>0 or not delta>0:raise ValueError('Positive regularization/smoothing')
    w=torch.linalg.solve(phi.T@phi/n+lam*torch.eye(d,dtype=phi.dtype),phi.T@target/n)
    accepted=0
    for iteration in range(maximum):
        e=phi@w-target;s=torch.sqrt(e.square()+delta*delta)
        g=phi.T@(e/s)/n+lam*w
        if float(g.abs().max())<=tol:
            return w,dict(stationarity=float(g.abs().max()),iterations=iteration,accepted=accepted,
                objective=float(objective(phi,target,w,lam,delta)))
        direction=torch.empty_like(w)
        curvature=delta*delta/s.pow(3)
        for j in range(target.shape[1]):
            h=phi.T@(curvature[:,j:j+1]*phi)/n+lam*torch.eye(d,dtype=phi.dtype)
            direction[:,j]=torch.linalg.solve(h,g[:,j])
        f=objective(phi,target,w,lam,delta);slope=(g*direction).sum();step=1.
        for backtrack in range(32):
            trial=w-step*direction
            if objective(phi,target,trial,lam,delta)<=f-1e-4*step*slope+1e-15:
                w=trial;accepted+=1;break
            step*=.5
        else:raise ValueError('Convex head line search failed')
    raise ValueError('Head stationarity not achieved; no implicit gradient claim')

class Robust(torch.autograd.Function):
    @staticmethod
    def forward(ctx,phi,target,lam,delta):
        w,diag=solve(phi,target,lam,delta)
        ctx.save_for_backward(phi.double(),target.double(),w)
        ctx.lam,ctx.delta=lam,delta
        return w
    @staticmethod
    def backward(ctx,upstream):
        phi,t,w=ctx.saved_tensors;n,d=phi.shape
        e=phi@w-t;s=torch.sqrt(e.square()+ctx.delta*ctx.delta)
        psi=e/s;curvature=ctx.delta*ctx.delta/s.pow(3)
        dphi=torch.zeros_like(phi);dt=torch.zeros_like(t)
        for j in range(t.shape[1]):
            h=phi.T@(curvature[:,j:j+1]*phi)/n+ctx.lam*torch.eye(d,dtype=phi.dtype)
            v=torch.linalg.solve(h,upstream[:,j])
            pv=phi@v
            dphi-=(psi[:,j:j+1]*v[None,:]+(pv*curvature[:,j])[:,None]*w[:,j][None,:])/n
            dt[:,j]=pv*curvature[:,j]/n
        return dphi,dt,None,None

def tests():
    torch.manual_seed(38)
    p=torch.randn(23,5,dtype=torch.float64,requires_grad=True)
    t=torch.randn(23,2,dtype=torch.float64,requires_grad=True)
    w,d=solve(p.detach(),t.detach())
    assert d['stationarity']<1e-9
    assert objective(p.detach(),t.detach(),w,.01,.01)<=objective(p.detach(),t.detach(),torch.zeros_like(w),.01,.01)
    assert torch.autograd.gradcheck(lambda a,b:Robust.apply(a,b,.01,.01),(p,t),
        eps=1e-5,atol=1e-5,rtol=1e-4,fast_mode=True)
    z=torch.zeros((19,1),dtype=torch.float64);one=torch.ones((19,1),dtype=torch.float64)
    u,diag=solve(one,z);assert torch.equal(u,torch.zeros_like(u))
    # Same constant basis: estimate location robustly in the presence of a single large outlier.
    y=torch.ones((19,1),dtype=torch.float64);y[-1]=100
    robust,diag=solve(one,y);ridge=torch.linalg.solve(one.T@one+19*.01*torch.eye(1,dtype=torch.float64),one.T@y)
    assert float((robust-1).abs())<float((ridge-1).abs())
    # Duplicating support is invariant to the declared mean-loss regularization.
    v,dd=solve(torch.cat([p.detach(),p.detach()]),torch.cat([t.detach(),t.detach()]))
    torch.testing.assert_close(w,v,atol=1e-8,rtol=1e-8)
    return dict(passed=True,numerical_checks=6,gradient_check='both design matrix and target',
        no_official_FIT_loaded=True,no_model_trained=True,stationarity=d['stationarity'])

if __name__=='__main__':print(tests())
