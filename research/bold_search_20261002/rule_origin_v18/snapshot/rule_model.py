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


class RuleEnsemble:
    def __init__(self,cfg):
        self.cfg=dict(cfg);self.residual=cfg['origin']=='residual';self.dictionary=cfg['dictionary']
        self.fixed_coefficients=cfg.get('coefficients','joint')=='generator'

    def _raw(self,x):return np.asarray(x[:,:22],np.float32)

    def _design(self,x,head):
        raw=self._raw(x)
        if self.dictionary=='linear':
            linear=np.clip(raw,self.low,self.high)
            return np.column_stack((np.ones(len(raw)),(linear-self.center)/self.scale))
        return np.column_stack((np.ones(len(raw)),indicators(raw,head['rules'])))

    def _generate(self,raw,target,seed):
        rules={};trees=[];constant=0.
        for index in range(24):
            rng=np.random.default_rng(int(seed)+index*104729)
            sample=rng.choice(len(raw),max(2,len(raw)//2),replace=False)
            tree=DecisionTreeRegressor(max_depth=3,min_samples_leaf=min(24,max(2,len(sample)//8)),
                                       max_features=.75,random_state=int(seed)+index)
            tree.fit(raw[sample],target[sample]);trees.append(tree)
            records=tree_paths(tree)
            if not records:constant+=float(tree.tree_.value[0,0,0])/24
            for node,rule,leaf in records:
                if rule is None:continue
                use=(leaf if self.dictionary=='leaf' else len(rule)>=2 if self.dictionary=='interaction' else True)
                if not use:continue
                rules[rule]=rules.get(rule,0.)+(float(tree.tree_.value[node,0,0])/24 if leaf else 0.)
        ordered=sorted(rules)
        R=indicators(raw,ordered);support=R.mean(0)
        # Leaf generation has positive FIT support. Remove only constant rules.
        keep=(support>0)&(support<1)
        constant+=sum(rules[rule] for rule,s in zip(ordered,support) if s==1)
        ordered=[rule for rule,k in zip(ordered,keep) if k]
        coefficients=np.r_[constant,[rules[rule] for rule in ordered]]
        head=dict(rules=ordered,coef=coefficients,trees=trees,solver=None)
        D=np.column_stack((np.ones(len(raw)),R[:,keep]))
        reconstructed=D@coefficients
        forest=np.mean(np.stack([t.predict(raw) for t in trees]),axis=0)
        error=float(np.max(np.abs(reconstructed-forest)))
        if self.dictionary in ('leaf','path') and error>1e-10:raise RuntimeError('Generator leaf reconstruction failed')
        diagnostic=dict(rule_count=len(ordered),multi_field_rule_count=sum(len(r)>=2 for r in ordered),
            min_support=float(support[keep].min()) if keep.any() else None,
            max_support=float(support[keep].max()) if keep.any() else None,
            dictionary_sha256=hashlib.sha256(pickle.dumps(ordered,protocol=4)).hexdigest(),
            generator_reconstruction_max_error=error,full_generator_reconstruction_expected=self.dictionary in ('leaf','path'),
            tree_count=24,full_FIT_labels_allowed=True,not_honest_estimation_forest=True,
            unnormalized_rules=True)
        return head,D,diagnostic

    def _predict(self,x,heads):
        x=validate(x,self.residual)
        if not heads:
            return x[:,22:].copy() if self.residual else np.broadcast_to(self.initial,(len(x),2)).copy()
        value=np.column_stack([self._design(x,h)@h['coef'] for h in heads])
        if self.residual:return np.column_stack((x[:,22],np.maximum(x[:,23]+self.units[1]*value[:,0],1e-6)))
        return np.maximum(value*self.units,1e-6)

    def fit(self,x,y,selection=None,fixed=None,seed=20261002):
        with threadpool_limits(limits=1):return self._fit(x,y,selection,fixed,seed)

    def _fit(self,x,y,selection,fixed,seed):
        x=validate(x,self.residual);y=np.asarray(y,float)
        if y.shape!=(len(x),2) or not np.isfinite(y).all() or (y<=0).any():raise ValueError('Positive FIT labels')
        maximum=int(self.cfg.get('max_steps',1) if fixed is None else fixed)
        if maximum not in (0,1):raise ValueError('One finite full solve, no epoch sweep')
        active=selection if fixed is None else None
        self.units=y.mean(0);self.initial=np.median(y,0);self.heads=[]
        raw=self._raw(x);self.low=np.quantile(raw,.025,axis=0);self.high=np.quantile(raw,.975,axis=0)
        linear=np.clip(raw,self.low,self.high);self.center=linear.mean(0);self.scale=np.maximum(linear.std(0),1e-12)
        target=((y[:,1]-x[:,23])/self.units[1])[:,None] if self.residual else y/self.units
        best=-np.inf;chosen=maximum;saved=None;curves=[];events=[]
        if active is not None:
            sx,sy=active;sx=validate(sx,self.residual);sy=np.asarray(sy,float)
            if sy.shape!=(len(sx),2) or not np.isfinite(sy).all() or (sy<=0).any():raise ValueError('Selection schema')

        def checkpoint(step,diagnostics):
            nonlocal best,chosen,saved
            p=self._predict(x,self.heads)
            row=dict(step=step,training=metric(y,p),diagnostics=diagnostics,
                original_Iron_exact=bool(np.array_equal(p[:,0],x[:,22])) if self.residual else None,
                FIT_floor_fraction=float((p<=1e-6).mean()),origin=self.cfg['origin'],dictionary=self.dictionary)
            if active is not None:
                row['selection']=metric(sy,self._predict(sx,self.heads));row['train_selection_score_gap']=row['training']['score']-row['selection']['score']
                if row['selection']['score']>best:best=row['selection']['score'];chosen=step;saved=copy.deepcopy(self.heads)
            curves.append(row)

        checkpoint(0,[])
        if maximum:
            diagnostics=[]
            for j in range(target.shape[1]):
                if self.dictionary=='linear':
                    head=dict(rules=[],coef=np.r_[0.,np.zeros(22)],trees=[],solver=None)
                    D=self._design(x,head);diag=dict(rule_count=0,multi_field_rule_count=0,tree_count=0,raw_linear_fields=22)
                else:head,D,diag=self._generate(raw,target[:,j],seed+170003*j)
                before=head['coef'].copy()
                if not self.fixed_coefficients:
                    head['coef'],head['solver']=sparse_absolute_solve(D,target[:,j],.001)
                diag.update(active_coefficient_count=int(np.count_nonzero(np.abs(head['coef'][1:])>1e-9)),
                    coefficient_change_RMS=float(np.sqrt(np.mean((head['coef']-before)**2))),
                    function_change_RMS=float(np.sqrt(np.mean((D@(head['coef']-before))**2))),
                    generator_MAE=float(np.mean(np.abs(D@before-target[:,j]))),
                    learned_MAE=float(np.mean(np.abs(D@head['coef']-target[:,j]))),solver=head['solver'],
                    coefficients=self.cfg.get('coefficients','joint'))
                self.heads.append(head);diagnostics.append(diag)
            events.append(dict(stage=1,head_diagnostics=diagnostics,full_solve_completed=True))
            checkpoint(1,diagnostics)
        if saved is not None:self.heads=saved
        self.chosen=chosen
        return dict(steps=chosen,curves=curves,stage_events=events,
            parameters=sum(len(h['coef'])+sum(3*len(r) for r in h['rules']) for h in self.heads),
            fixed_ignores_selection=fixed is not None,selection_labels_in_optimizer=False,
            external_weights_used=False,direct_origin_reads_baseline_slots=False,
            supplied_baseline_requires_row_excluded_FIT=self.residual,query_baseline_must_use_FIT_only_teacher=self.residual,
            dictionary_generation_FIT_only=True,no_teacher_or_data_files_read=True,one_cpu_thread=True,
            complete_author_RuleFit_reproduction=False,source='FIT-only conjunctive rules with joint sparse original-unit absolute loss')

    def predict(self,x):return self._predict(x,self.heads)


def create(cfg):return RuleEnsemble(cfg)


def recommended_configs():
    c=dict(method='rule_absolute_ensemble',max_steps=1)
    return [dict(c,id='R_leaf_fixed_time',origin='residual',dictionary='leaf',coefficients='generator'),
            dict(c,id='R_leaf_joint_time',origin='residual',dictionary='leaf',coefficients='joint'),
            dict(c,id='R_path_joint_time',origin='residual',dictionary='path',coefficients='joint'),
            dict(c,id='R_interaction_joint_time',origin='residual',dictionary='interaction',coefficients='joint'),
            dict(c,id='R_linear_time',origin='residual',dictionary='linear',coefficients='joint'),
            dict(c,id='R_path_direct',origin='direct',dictionary='path',coefficients='joint')]
