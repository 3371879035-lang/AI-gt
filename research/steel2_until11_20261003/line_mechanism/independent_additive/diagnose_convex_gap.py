"""Exact old additive E212 function-space diagnostic, not a model candidate.

Each evaluation is strictly contained in one current selection-fit world.
No root selection-valid or outer labels are indexed. Preprocessing refits on
the two current-fit half-folds, and physical LAD is globally solved by LP.
The unpenalized full-fit certificate is a lower bound ONLY for this fixed
9-RBF/field space, not for arbitrary learned additive functions or noise.
"""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
from pathlib import Path
import hashlib,json,time,warnings
import numpy as np
import torch
from scipy.optimize import linprog,OptimizeWarning
from scipy.sparse import csr_matrix,hstack,vstack,eye
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
SESSION=HERE.parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def bind(p):return dict(path=str(p),sha256=sha(p))

class Features:
    def __init__(self,x,names):
        self.cat=names.index('spout_no');self.numeric=[j for j in range(22) if j!=self.cat]
        self.center=np.nanmedian(np.where(np.isfinite(x),x,np.nan),0)
        self.center=np.where(np.isfinite(self.center),self.center,0)
        filled=np.where(np.isfinite(x),x,self.center)
        self.scale=np.maximum(filled.std(0),1e-6);self.levels=np.unique(filled[:,self.cat])
    def transform(self,x,nonlinear):
        filled=np.where(np.isfinite(x),x,self.center)
        z=np.clip((filled[:,self.numeric]-self.center[self.numeric])/self.scale[self.numeric],-8,8)
        cat=np.column_stack([filled[:,self.cat]==v for v in self.levels])
        # E212 has one-hot unknown and RBFs thereof; those functions are
        # exactly spanned by nominal offsets, with unknown coefficient0 in fit.
        if not nonlinear:return np.c_[np.ones(len(x)),z,cat]
        tz=torch.from_numpy(z.astype('float32'))
        rbf=torch.exp(-((tz[:,:,None]-torch.linspace(-3,3,9)[None,None,:])/.75).square()).numpy()
        return np.c_[np.ones(len(x)),tz.numpy(),rbf.reshape(len(x),-1),cat]

def solve(a,y):
    center=np.median(y);scale=max(y.std(),1e-6);truth=(y-center)/scale
    n,d=a.shape
    # Numerical preconditioning: a=U*S*Vt, retain every numerical nonzero
    # singular direction at LAPACK machine-precision threshold only. Record
    # projection and coefficient back-map error; never use target-based rank.
    u,s,vt=np.linalg.svd(a,full_matrices=False)
    threshold=np.finfo(float).eps*max(a.shape)*s[0]
    rank=int((s>threshold).sum());q=u[:,:rank]*np.sqrt(n)
    reconstruction=float(np.max(abs(a-(u[:,:rank]*s[:rank])@vt[:rank])))
    if reconstruction>1e-10:raise AssertionError('Column-space preconditioner changed original design')
    sp=csr_matrix(q);ident=eye(n,format='csr')
    lhs=vstack((hstack((sp,-ident)),hstack((-sp,-ident))),format='csr')
    with warnings.catch_warnings():
      warnings.simplefilter('ignore',OptimizeWarning)
      r=linprog(np.r_[np.zeros(rank),np.ones(n)/n],A_ub=lhs,b_ub=np.r_[truth,-truth],bounds=[(None,None)]*rank+[(0,None)]*n,
        method='highs',options=dict(threads=1,time_limit=20.,primal_feasibility_tolerance=1e-7,dual_feasibility_tolerance=1e-7))
    if not r.success:raise RuntimeError('Uncertified LP '+r.message)
    alpha=r.x[:rank];beta=vt[:rank].T@(alpha*np.sqrt(n)/s[:rank]);pred=q@alpha
    backmap_error=float(np.max(abs(a@beta-pred)))
    if backmap_error>1e-6:raise AssertionError('Original-design prediction backmap uncertified '+str(backmap_error))
    resid=pred-truth
    gap=abs(abs(resid).mean()-r.fun);maxviolation=max(float((lhs@r.x-np.r_[truth,-truth]).max()),0.)
    dual_objective=float(np.dot(np.r_[truth,-truth],r.ineqlin.marginals))
    dual_gap=abs(float(r.fun)-dual_objective)
    stationarity=float(abs(np.r_[np.zeros(rank),np.ones(n)/n]-lhs.T@r.ineqlin.marginals-r.lower.marginals-r.upper.marginals).max())
    if dual_gap>1e-6 or stationarity>1e-6:raise AssertionError('LP dual certificate failed')
    if gap>1e-6 or maxviolation>1e-6:
      failure=dict(status='UNCERTIFIED_NUMERICAL_LP',normalized_gap=float(gap),max_violation=float(maxviolation),solver_message=r.message,fit_rows=n,width=d)
      (HERE/'LP_FIRST_FAILURE.json').write_text(json.dumps(failure,indent=2)+'\n','utf-8')
      raise AssertionError('Solver primal/cost validation failed '+json.dumps(failure))
    return beta,center,scale,dict(success=True,status=int(r.status),iterations=int(r.nit),normalized_primal_cost_consistency=float(gap),normalized_primal_dual_gap=dual_gap,dual_stationarity_max=stationarity,max_constraint_violation=maxviolation,
      normalized_LAD=float(abs(resid).mean()),fit_physical_MAE=float(abs(center+scale*pred-y).mean()),width=d,fit_rows=n,
      numerical_column_rank=rank,numerical_zero_threshold=float(threshold),design_reconstruction_max=reconstruction,backmap_prediction_max=backmap_error,
      coefficient_L2=float(np.linalg.norm(beta)),minimum_retained_singular_value=float(s[rank-1]),float32_RBF_matches_old_source=True)

def main():
    started=time.perf_counter();protocol=SESSION/'data/protocol.json';dataset=SESSION/'data/dataset.npz'
    p=json.loads(protocol.read_text('utf-8'));rows=[];certificates=[]
    with np.load(dataset,allow_pickle=True) as z:
      x=np.array(z['X']);names=z['names'].tolist()
      for fold in ('dev0','dev1'):
        ip=SESSION/'data/parents_w07'/fold/'predictions.npz'
        with np.load(ip,allow_pickle=False) as indices:
          ix=np.array(indices['selection_train_idx'],dtype=int)
        # This is the only target indexing operation: current selection-fit.
        truth=np.array(z['y'][ix,1]);xx=x[ix]
        perm=np.random.default_rng(261003).permutation(len(ix));halves=np.array_split(perm,2)
        oof={False:np.empty(len(ix)),True:np.empty(len(ix))}
        for h in range(2):
          ev=halves[h];tr=halves[1-h];prep=Features(xx[tr],names)
          for nonlinear in (False,True):
            a=prep.transform(xx[tr],nonlinear);beta,center,scale,diag=solve(a,truth[tr]);pred=center+scale*(prep.transform(xx[ev],nonlinear)@beta)
            oof[nonlinear][ev]=pred
            rows.append(dict(world=fold,half=h,arm='E212_fixed_RBF_exact_LAD' if nonlinear else 'linear_exact_LAD',
              train_row_ids_sha256=hashlib.sha256(ix[tr].astype('<i8').tobytes()).hexdigest(),eval_row_ids_sha256=hashlib.sha256(ix[ev].astype('<i8').tobytes()).hexdigest(),
              disjoint=bool(set(ix[tr]).isdisjoint(ix[ev])),root_inner_or_outer_labels_used=False,solver=diag,eval_physical_MAE=float(abs(pred-truth[ev]).mean()),negative_eval_predictions=int((pred<=0).sum())))
            print(json.dumps(dict(event='half_done',world=fold,half=h,nonlinear=nonlinear,fit=diag['fit_physical_MAE'],eval=rows[-1]['eval_physical_MAE'])),flush=True)
        prep=Features(xx,names);beta,center,scale,diag=solve(prep.transform(xx,True),truth)
        certificates.append(dict(world=fold,index_source=bind(ip),official_selection_fit_rows=len(ix),row_ids_sha256=hashlib.sha256(ix.astype('<i8').tobytes()).hexdigest(),full_fit_certificate=diag,
          linear_OOF_MAE=float(abs(oof[False]-truth).mean()),fixed_RBF_OOF_MAE=float(abs(oof[True]-truth).mean()),
          RBF_OOF_gain_vs_linear=float(abs(oof[False]-truth).mean()-abs(oof[True]-truth).mean()),
          interpretation='Global optimum only in fixed E212 function space; half-fit evaluation is a restricted honest diagnostic, not official outer result.'))
    report=dict(status='FIT_CONTAINED_DIAGNOSTIC_COMPLETE',source=bind(Path(__file__)),dataset=bind(dataset),protocol=bind(protocol),history_audit=bind(HERE/'HISTORY_AUDIT.json'),
      reference_source=bind(SESSION.parent/'20261002_until22/edge_function_models.py'),threads=1,half_rows=rows,certificates=certificates,seconds=time.perf_counter()-started,
      raw_row_level_outputs_published=False,query_label_access=False,model_candidate=False,training_queue_started=False,
      scope='Counterfactual exact physical LAD optimization in historical fixed additive RBF space; no hyperparameter/seed search, no old warm weights, no full-budget neural training.')
    (HERE/'CONVEX_GAP_DIAGNOSTIC.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n','utf-8')
    print(json.dumps(dict(status=report['status'],seconds=report['seconds'],certificates=certificates,sha256=sha(HERE/'CONVEX_GAP_DIAGNOSTIC.json')),ensure_ascii=False),flush=True)

if __name__=='__main__':
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):main()
