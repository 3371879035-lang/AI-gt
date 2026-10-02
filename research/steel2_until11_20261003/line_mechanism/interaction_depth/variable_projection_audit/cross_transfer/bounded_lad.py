"""Raw physical LAD in ORIGINAL head coordinates with fixed warm L1 budget.

D must already contain the physical decoder scale; offset contains its center.
No rank reduction, column scaling/deletion, ridge, smoothing or budget tuning.
This helper sees fit rows only. It neither loads artifacts nor trains a body.
"""
import os
for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_key]='1'
import warnings
import numpy as np
from scipy.optimize import linprog, OptimizeWarning
from scipy.sparse import csr_matrix, eye, hstack, vstack
from threadpoolctl import threadpool_limits

def _solve(D, y, warm_head, B, *, weight, offset=0., tolerance=1e-7, time_limit=45.):
    """Return beta, fit prediction, envelope sensitivity, certificate.

    Budget B is fixed independently of labels; supplied reference head is feasible.
    D's columns MUST map one-to-one to original executable head coordinates.
    Caller retains this budget and the same column semantics during body updates.
    Sensitivity is one optimal-dual envelope subgradient, not a smooth Hessian.
    No guarantee of differentiability, generalization, or float32 serving accuracy.
    """
    D=np.asarray(D,dtype=np.float64); y=np.asarray(y,dtype=np.float64)
    warm=np.asarray(warm_head,dtype=np.float64)
    if D.ndim!=2 or y.shape!=(len(D),) or warm.shape!=(D.shape[1],) or not len(D) or not D.shape[1]:
        raise ValueError('Original D[n,p], target[n], feasible reference_head[p] required')
    off=np.broadcast_to(np.asarray(offset,dtype=np.float64),y.shape).copy()
    if not all(np.isfinite(z).all() for z in (D,y,warm,off)):
        raise ValueError('Finite arrays required')
    if not np.isfinite(B) or B<0 or not np.isfinite(weight) or weight<=0 or not np.isfinite(time_limit) or time_limit<=0:
        raise ValueError('Finite nonnegative fixed budget, positive weight/time limit required')
    if abs(warm).sum()>B:raise ValueError('Warm head exceeds fixed budget')
    n,p=D.shape; denom=n/float(weight)
    # Variables beta[p], residual_epigraph[n], head_absolute[p].
    S=csr_matrix(D); I=eye(n,format='csr'); J=eye(p,format='csr')
    zn=csr_matrix((n,p)); zp=csr_matrix((p,n))
    A=vstack((hstack((S,-I,zn)),hstack((-S,-I,zn)),
              hstack((J,zp,-J)),hstack((-J,zp,-J)),
              hstack((csr_matrix((1,p+n)),csr_matrix(np.ones((1,p)))))),format='csr')
    truth=y-off; rhs=np.r_[truth,-truth,np.zeros(2*p),B]
    c=np.r_[np.zeros(p),np.full(n,1/denom),np.zeros(p)]
    with threadpool_limits(limits=1),warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='Unrecognized options detected.*',category=OptimizeWarning)
        lp=linprog(c,A_ub=A,b_ub=rhs,bounds=[(None,None)]*p+[(0,None)]*(n+p),
                   method='highs',options={'threads':1,'time_limit':float(time_limit),
                   'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
    if not lp.success:raise RuntimeError('Uncertified bounded LAD: '+lp.message)
    beta=lp.x[:p]; prediction=off+D@beta; primal=float(abs(prediction-y).sum()/denom)
    marg=lp.ineqlin.marginals; upper=marg[:n].copy(); lower=marg[n:2*n].copy()
    warm_risk=float(abs(off+D@warm-y).sum()/denom)
    warm_primal=np.r_[warm,abs(off+D@warm-y),abs(warm)]
    checks={'physical_cost_consistency':abs(primal-float(lp.fun)),
            'primal_dual_gap':abs(float(lp.fun)-float(rhs@marg)),
            'max_constraint_violation':max(0.,float((A@lp.x-rhs).max())),
            'stationarity_max':float(abs(c-A.T@marg-lp.lower.marginals-lp.upper.marginals).max()),
            'inequality_complementarity_max':float(abs(marg*(rhs-A@lp.x)).max()),
            'bound_complementarity_max':float(abs(lp.lower.marginals[p:]*lp.x[p:]).max()),
            'raw_head_budget_violation':max(0.,float(abs(beta).sum()-B)),
            'warm_budget_violation':max(0.,float(abs(warm).sum()-B)),
            'warm_full_constraint_violation':max(0.,float((A@warm_primal-rhs).max())),
            'not_worse_than_warm_violation':max(0.,primal-warm_risk),
            'original_column_backmap_max':float(abs(prediction-(off+D@lp.x[:p])).max())}
    if max(checks.values())>tolerance:raise AssertionError('Certificate failed '+str(checks))
    sensitivity=(lower-upper)[:,None]*beta[None,:]
    cert={'success':True,'objective':'weight * mean absolute residual in supplied design/target coordinates',
          'weight':float(weight),'budget_origin':'fixed supplied original-coordinate L1 budget; caller must bind lawful warm head including bias',
          'warm_budget':B,'head_L1':float(abs(beta).sum()),'warm_fit_risk':warm_risk,
          'optimized_fit_risk':primal,'solver_fun':float(lp.fun),'dual_objective':float(rhs@marg),
          'budget_dual':float(marg[-1]),'iterations':int(lp.nit),'rows':n,'raw_columns':p,
          'checks':checks,'column_transform':'identity; duplicate/masked zero columns retained',
          'serving_check':'caller must separately check original graph float32 serving; no claim here',
          'envelope':'(lower marginal - upper marginal) outer beta; supplied D coordinates; marginals include weight/N',
          'nonsmooth_not_classical_implicit_hessian':True,'generalization_evidence':False}
    return {'beta':beta,'prediction':prediction,'sensitivity':sensitivity,
            'objective':primal,'envelope_design_gradient':sensitivity,
            'residual_sensitivity':lower-upper,
            'primal_vector':lp.x.copy(),'inequality_marginals':marg.copy(),
            'lower_bound_marginals':lp.lower.marginals.copy(),
            'upper_bound_marginals':lp.upper.marginals.copy(),
            'inequality_slack':rhs-A@lp.x,
            'upper_marginal':upper,'lower_marginal':lower,'certificate':cert}

def solve_bounded_lad(design, normalized_target, budget, weight=1.0, time_limit=45.0):
    """min weight*mean|D beta-target|, sumabs(beta)<=fixed budget.

    Original raw columns are retained, including bias and zero/duplicate columns.
    Caller fixes budget=sumabs(lawful warm beta) before target fitting and retains
    it for every body step and neutral control. No automatic budget tuning.
    Returned residual_sensitivity includes weight/N; envelope_design_gradient
    is its outer product with beta. At nonsmooth points this is an optimal-dual
    subgradient selection; every body proposal still needs reoptimization.
    """
    D=np.asarray(design,dtype=np.float64)
    if D.ndim!=2:raise ValueError('design must be a matrix')
    out=_solve(D,normalized_target,np.zeros(D.shape[1]),float(budget),
               weight=float(weight),time_limit=time_limit)
    cert=out['certificate']
    cert['fixed_head_L1_budget']=cert.pop('warm_budget')
    cert['zero_reference_fit_risk']=cert.pop('warm_fit_risk')
    cert['caller_warm_head_not_supplied_or_verified']=True
    cert['checks']['zero_reference_budget_violation']=cert['checks'].pop('warm_budget_violation')
    cert['checks']['zero_reference_full_constraint_violation']=cert['checks'].pop('warm_full_constraint_violation')
    cert['checks']['not_worse_than_zero_reference_violation']=cert['checks'].pop('not_worse_than_warm_violation')
    return out

def solve(D,y,warm_head,*,offset=0.,tolerance=1e-7):
    """Physical wrapper: D already includes scale, offset is decoder center."""
    y=np.asarray(y,dtype=np.float64); warm=np.asarray(warm_head,dtype=np.float64)
    if not np.isfinite(y).all() or np.any(y<=0):raise ValueError('Positive physical y required')
    out=_solve(D,y,warm,float(abs(warm).sum()),weight=len(y)/float(y.sum()),
               offset=offset,tolerance=tolerance)
    out['certificate']['objective']='sum physical absolute residual / sum physical y'
    out['certificate']['budget_origin']='sumabs same lawful warm head including bias; no label tuning'
    return out
