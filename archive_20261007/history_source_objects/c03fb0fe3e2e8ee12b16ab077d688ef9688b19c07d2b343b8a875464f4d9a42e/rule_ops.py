"""FIT-only RuleFit-inspired dictionary and sparse absolute-risk LP.

Friedman/Popescu 2008 equations 6/7/10. Finite fixed-depth bagged
generators, unnormalized Boolean rules and one declared penalty, not the
author's entire ISLE/tuning procedure. No external weights or data.
"""
import os
for _key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_key]='1'
import copy
import hashlib
import pickle
import warnings
import numpy as np
from scipy import sparse
from scipy.optimize import linprog, OptimizeWarning
from sklearn.tree import DecisionTreeRegressor
from threadpoolctl import threadpool_limits


def metric(y,p):
    e=np.abs(np.asarray(y)-p).sum(0)/np.abs(y).sum(0)
    return dict(wmape_iron=float(e[0]),wmape_time=float(e[1]),score=float(100-50*e.sum()))


def validate(x,residual):
    x=np.asarray(x,float)
    if x.ndim!=2 or x.shape[1]!=24 or not np.isfinite(x[:,:22]).all():raise ValueError('Finite raw22 required')
    if residual and (not np.isfinite(x[:,22:]).all() or (x[:,22:]<=0).any()):raise ValueError('Lawful positive parent required')
    return x


def canonical(path):
    intervals={}
    for field,lower,upper in path:
        lo,hi=intervals.get(int(field),(-np.inf,np.inf))
        intervals[int(field)]=(max(lo,float(lower)),min(hi,float(upper)))
    if any(lo>=hi for lo,hi in intervals.values()):return None
    return tuple((field,lo,hi) for field,(lo,hi) in sorted(intervals.items()))


def tree_paths(tree):
    """All nonroot nodes, repeated fields intersected; lower < x <= upper."""
    t=tree.tree_;records=[]
    def visit(node,path):
        rule=canonical(path)
        leaf=t.children_left[node]<0
        if node!=0:records.append((node,rule,leaf))
        if not leaf:
            f=int(t.feature[node]);threshold=float(t.threshold[node])
            visit(int(t.children_left[node]),path+[(f,-np.inf,threshold)])
            visit(int(t.children_right[node]),path+[(f,threshold,np.inf)])
    visit(0,[])
    return records


def indicators(x,rules):
    # sklearn trees cast input to float32. Preserve those exact boundary semantics.
    x=np.asarray(x,np.float32)
    columns=[]
    for rule in rules:
        keep=np.ones(len(x),bool)
        for field,lower,upper in rule:
            values=x[:,field].astype(np.float64)
            keep&=(values>lower)&(values<=upper)
        columns.append(keep)
    return np.column_stack(columns).astype(float) if columns else np.zeros((len(x),0))


def sparse_absolute_solve(design,target,penalty=.001):
    """min mean |D beta-y| + lambda sum(nonintercept |beta|).

    Sparse epigraph LP with free beta, nonnegative residual and coefficient
    epigraphs. HiGHS numerical primal/dual checks are required, not an exact
    arithmetic optimality proof.
    """
    D=np.asarray(design,float);y=np.asarray(target,float)
    if D.ndim!=2 or y.shape!=(len(D),) or len(D)==0 or D.shape[1]==0 or not np.isfinite(D).all() or not np.isfinite(y).all():raise ValueError('Finite nonempty LP')
    if penalty<0:raise ValueError('Nonnegative penalty')
    n,p=D.shape;Ds=sparse.csr_matrix(D);In=sparse.eye(n,format='csr');Ip=sparse.eye(p,format='csr')
    zn=sparse.csr_matrix((n,p));zp=sparse.csr_matrix((p,n))
    A=sparse.vstack((sparse.hstack((Ds,-In,zn)),sparse.hstack((-Ds,-In,zn)),
                    sparse.hstack((Ip,zp,-Ip)),sparse.hstack((-Ip,zp,-Ip))),format='csr')
    b=np.r_[y,-y,np.zeros(2*p)]
    c=np.r_[np.zeros(p),np.full(n,1/n),np.r_[0.,np.full(p-1,penalty)]]
    with warnings.catch_warnings():
        # scipy forwards this documented HiGHS option; one worker must not start a pool.
        warnings.filterwarnings('ignore',category=OptimizeWarning,message='Unrecognized options detected.*')
        result=linprog(c,A_ub=A,b_ub=b,bounds=[(None,None)]*p+[(0,None)]*(n+p),
                       method='highs',options={'threads':1,'primal_feasibility_tolerance':1e-8,'dual_feasibility_tolerance':1e-8})
    if not result.success:raise RuntimeError('Invalid LP solve: '+result.message)
    beta=result.x[:p]
    primal=float(np.mean(np.abs(D@beta-y))+penalty*np.abs(beta[1:]).sum())
    dual=float(b@result.ineqlin.marginals)
    violation=float(max(0.,np.max(A@result.x-b)))
    gap=float(abs(primal-dual));stationarity=float(np.max(np.abs(c-A.T@result.ineqlin.marginals-result.lower.marginals-result.upper.marginals)))
    tolerance=2e-6*max(1.,abs(primal))
    if violation>tolerance or gap>tolerance or abs(primal-result.fun)>tolerance or stationarity>tolerance:raise RuntimeError('Primal/dual LP check failed')
    return beta,dict(primal_objective=primal,dual_objective=dual,primal_dual_gap=gap,
        maximum_primal_violation=violation,stationarity=stationarity,solver_objective=float(result.fun),
        numerical_optimality_checked=True,solver_iterations=int(result.nit),fixed_penalty=float(penalty),
        intercept_unpenalized=True,loss='mean absolute residual in FIT mean target units')


