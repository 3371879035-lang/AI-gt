"""D1 smooth strongly-convex head adjoint and exact-LAD acceptance.

Only synthetic explicit tensors at this source gate. No train/data loaders.
Smooth heads propose BODY changes; newly solved exact heads decide acceptance.
"""
import torch
from exact_lad import solve_lad

LAMBDA=.002
EPSILON=.01
MAX_NEWTON=100
STATIONARITY_TOL=1e-10
MAX_BACKTRACK=30
BODY_STEP=.01 # Synthetic interface placeholder; actual budget not authorized.

def head_objective(beta,design,anchor,time,scale,lambda_l2=LAMBDA,epsilon=EPSILON):
    r=(anchor+design@beta-time)/scale
    return (r.square()+epsilon**2).sqrt().mean()+lambda_l2/2*beta.square().sum()

def head_derivatives(beta,design,anchor,time,scale,lambda_l2=LAMBDA,epsilon=EPSILON):
    A=design/scale;r=(anchor+design@beta-time)/scale
    q=(r.square()+epsilon**2).sqrt()
    gradient=A.T@(r/q)/len(r)+lambda_l2*beta
    hessian=A.T@((epsilon**2/q.pow(3))[:,None]*A)/len(r)+lambda_l2*torch.eye(len(beta),dtype=beta.dtype,device=beta.device)
    return gradient,hessian

def solve_smooth_head(design,anchor,fit_time,scale,lambda_l2=LAMBDA,epsilon=EPSILON):
    if design.shape!=(len(fit_time),96) or lambda_l2!=LAMBDA or epsilon!=EPSILON:raise ValueError('fixed96/lambda/epsilon')
    # Solve numerical beta; full theta dependency is recovered by exact adjoint,
    # not by differentiating Newton history or pretending detached beta is full.
    A=design.detach();a=anchor.detach();t=fit_time.detach()
    beta=torch.zeros(96,dtype=A.dtype,device=A.device)
    iterations=0
    for iterations in range(MAX_NEWTON):
        g,H=head_derivatives(beta,A,a,t,scale,lambda_l2,epsilon)
        if float(g.abs().max())<=STATIONARITY_TOL:break
        step=torch.linalg.solve(H,g)
        old=head_objective(beta,A,a,t,scale,lambda_l2,epsilon)
        alpha=1.
        for _ in range(MAX_BACKTRACK):
            trial=beta-alpha*step
            value=head_objective(trial,A,a,t,scale,lambda_l2,epsilon)
            if value<=old-1e-4*alpha*(g@step):break
            alpha*=.5
        else:raise RuntimeError('smooth head line search failed')
        beta=trial
    g,H=head_derivatives(beta,A,a,t,scale,lambda_l2,epsilon)
    eigen=torch.linalg.eigvalsh(H)
    report=dict(converged=bool(g.abs().max()<=STATIONARITY_TOL),iterations=iterations+1,stationarity_linf=float(g.abs().max()),
                min_hessian_eigenvalue=float(eigen.min()),lambda_l2=lambda_l2,epsilon=epsilon,objective=float(head_objective(beta,A,a,t,scale,lambda_l2,epsilon)))
    if not report['converged'] or report['min_hessian_eigenvalue']<lambda_l2*.999999:raise RuntimeError('smooth strongly-convex head certificate failed '+str(report))
    return dict(beta=beta,certificate=report)

def gradient_tuple(value,theta,retain_graph=True):
    keys=list(theta)
    gradients=torch.autograd.grad(value,[theta[n] for n in keys],retain_graph=retain_graph,allow_unused=True)
    return {n:(torch.zeros_like(theta[n]) if g is None else g) for n,g in zip(keys,gradients)}

def head_adjoint_vjp(theta,split_data,solution=None):
    """Full derivative ∂theta J - vᵀ ∂theta∇betaF, Hᵀv=∂betaJ.

    Returned stopped gradient is the explicit partial for a causal control.
    Neither anchor nor design is detached on either derivative path.
    """
    view=split_data['view'];scale=split_data['scale'];halves=split_data['halves']
    full={n:torch.zeros_like(v) for n,v in theta.items()};stopped={n:torch.zeros_like(v) for n,v in theta.items()}
    loss=0.;certs=[]
    for k in range(2):
        train=halves[k];test=halves[1-k]
        a,A=view(theta,train['X']);b,B=view(theta,test['X'])
        sol=solve_smooth_head(A,a,train['time'],scale) if solution is None else solution[k]
        beta=sol['beta'].detach().clone().requires_grad_(True)
        transfer=.5*((((b+B@beta-test['time'])/scale).square()+EPSILON**2).sqrt()).mean()
        q,=torch.autograd.grad(transfer,beta,retain_graph=True)
        stationarity,H=head_derivatives(beta,A,a,train['time'],scale)
        v=torch.linalg.solve(H.detach().T,q.detach())
        residual=H.detach().T@v-q.detach()
        explicit=gradient_tuple(transfer,theta)
        mixed=gradient_tuple(stationarity@v,theta)
        for n in full:full[n]=full[n]+explicit[n]-mixed[n];stopped[n]=stopped[n]+explicit[n]
        loss+=float(transfer.detach())
        certs.append({**sol['certificate'],'adjoint_residual_linf':float(residual.abs().max()),'head_transfer_gradient_norm':float(q.detach().norm())})
    return dict(gradient=full,stopped_gradient=stopped,smooth_transfer=loss,certificates=certs)

def solve_exact_cross_risk(theta,split_data):
    """Both Ck exact LAD re-solved at supplied theta, tested on opposite Ck."""
    view=split_data['view'];scale=split_data['scale'];halves=split_data['halves'];certs=[];risk=0.;betas=[];minimum=float('inf')
    for k in range(2):
        train=halves[k];test=halves[1-k]
        a,A=view(theta,train['X']);b,B=view(theta,test['X'])
        beta,certificate=solve_lad((A/scale).detach().cpu().numpy(),((train['time']-a)/scale).detach().cpu().numpy(),lambda_l2=LAMBDA)
        beta=torch.tensor(beta,dtype=A.dtype,device=A.device)
        fit=a+A@beta;pred=b+B@beta
        minimum=min(minimum,float(fit.detach().min()),float(pred.detach().min()))
        if not torch.isfinite(fit).all() or not torch.isfinite(pred).all() or minimum<=0:raise FloatingPointError('exact finalmean positivity')
        risk+=.5*float(((pred-test['time']).abs()/scale).mean().detach())
        certs.append(certificate);betas.append(beta)
    return dict(exact_cross_risk=risk,betas=betas,certificates=certs,finalmean_minimum=minimum,heads_re_solved=True)

def propose_body_trial(theta,gradient,step=BODY_STEP):
    if step!=BODY_STEP:raise ValueError('synthetic fixed opportunity step')
    norm=torch.sqrt(sum(v.square().sum() for v in gradient.values()))
    if not torch.isfinite(norm) or norm<=0:raise ValueError('finite nonzero BODY gradient')
    return {n:(v-step*gradient[n]/norm).detach().clone().requires_grad_(True) for n,v in theta.items()}

def accept_re_solved_transfer(trial,risk_before,split_data):
    after=solve_exact_cross_risk(trial,split_data)
    accepted=after['exact_cross_risk']<risk_before['exact_cross_risk']-1e-10
    return dict(accepted=accepted,exact_risk_before=risk_before['exact_cross_risk'],exact_risk_after=after['exact_cross_risk'],
                finalmean_minimum=after['finalmean_minimum'],exact_certificates=after['certificates'],heads_re_solved=True,smooth_descent_not_used_for_acceptance=True)

def smooth_cross_value(theta,split_data):
    loss=0.;view=split_data['view'];scale=split_data['scale'];halves=split_data['halves']
    for k in range(2):
        train,test=halves[k],halves[1-k]
        a,A=view(theta,train['X']);b,B=view(theta,test['X'])
        beta=solve_smooth_head(A,a,train['time'],scale)['beta']
        loss+=.5*float(((((b+B@beta-test['time'])/scale).square()+EPSILON**2).sqrt()).mean().detach())
    return loss

def numerical_geometry(theta,view,X,chunk):
    anchors=[];designs=[]
    with torch.no_grad():
        for start in range(0,len(X),chunk):
            a,A=view(theta,X[start:start+chunk]);anchors.append(a);designs.append(A)
    return torch.cat(anchors),torch.cat(designs)

def streamed_head_adjoint_vjp(theta,split_data,geometry_vjp=None,chunk=16):
    """Numerical global head/H/q, then exact small-graph geometry VJPs.

    For F mixed derivative, row weights are derived analytically from
    vᵀ∇betaF = mean((D v /m) psi((a+D beta-y)/m)) + lambda vᵀbeta.
    Both d(anchor)/dtheta and d(design)/dtheta contributions remain present.
    """
    view=split_data['view'];scale=split_data['scale'];halves=split_data['halves']
    numeric=[numerical_geometry(theta,view,h['X'],chunk) for h in halves]
    weights_a=[torch.zeros_like(v[0]) for v in numeric]
    weights_D=[torch.zeros_like(v[1]) for v in numeric]
    stopped_a=[torch.zeros_like(v[0]) for v in numeric]
    stopped_D=[torch.zeros_like(v[1]) for v in numeric]
    loss=0.;certs=[]
    for k in range(2):
        a,A=numeric[k];b,B=numeric[1-k];train,test=halves[k],halves[1-k]
        sol=solve_smooth_head(A,a,train['time'],scale);beta=sol['beta']
        train_r=(a+A@beta-train['time'])/scale;test_r=(b+B@beta-test['time'])/scale
        train_q=(train_r.square()+EPSILON**2).sqrt();test_q=(test_r.square()+EPSILON**2).sqrt()
        psi=train_r/train_q;prime=EPSILON**2/train_q.pow(3)
        explicit_a=.5*(test_r/test_q)/scale/len(test_r)
        explicit_D=explicit_a[:,None]*beta
        q=B.T@explicit_a
        _,H=head_derivatives(beta,A,a,train['time'],scale)
        v=torch.linalg.solve(H.T,q)
        projection=A@v/scale
        mixed_a=projection*prime/scale/len(train_r)
        mixed_D=(psi[:,None]*v[None,:]/scale+mixed_a[:,None]*beta*len(train_r))/len(train_r)
        weights_a[k]-=mixed_a;weights_D[k]-=mixed_D
        weights_a[1-k]+=explicit_a;weights_D[1-k]+=explicit_D
        stopped_a[1-k]+=explicit_a;stopped_D[1-k]+=explicit_D
        loss+=.5*float(test_q.mean())
        certs.append({**sol['certificate'],'adjoint_residual_linf':float((H.T@v-q).abs().max())})
    def accumulate(wa,wd):
        result={n:torch.zeros_like(v) for n,v in theta.items()}
        for k,h in enumerate(halves):
            for start in range(0,len(h['X']),chunk):
                end=start+chunk;X=h['X'][start:end]
                if geometry_vjp is None:
                    a,A=view(theta,X)
                    gradient=gradient_tuple((a*wa[k][start:end]).sum()+(A*wd[k][start:end]).sum(),theta,retain_graph=False)
                else:gradient=geometry_vjp(theta,X,wa[k][start:end],wd[k][start:end])
                for n in result:result[n]+=gradient[n]
        return result
    return dict(gradient=accumulate(weights_a,weights_D),stopped_gradient=accumulate(stopped_a,stopped_D),smooth_transfer=loss,
                certificates=certs,numerical_global_heads=True,implicit_mixed_term_included=True,chunk=chunk,member_streaming=geometry_vjp is not None)
