"""Disjoint raw-target rule generation and sparse residual estimation.

Only dictionary/head label roles are separated; no end-to-end honesty or
Wager/Athey consistency theorem is claimed for this T2/global LP pipeline.
"""
import os
for _key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_key]='1'
import copy
import hashlib
import pickle
import numpy as np
from sklearn.tree import DecisionTreeRegressor
from threadpoolctl import threadpool_limits
from rule_ops import metric,validate,tree_paths,indicators,sparse_absolute_solve


def roles(n,seed):
    if n<16:raise ValueError('At least sixteen FIT rows for disjoint roles')
    order=np.random.default_rng(int(seed)+19319).permutation(n);b=n//2
    return [(order[:b].copy(),order[b:].copy()),(order[b:].copy(),order[:b].copy())]


def digest(value):return hashlib.sha256(pickle.dumps(value,protocol=4)).hexdigest()


def generate_dictionary(raw,raw_target,generation,seed,dictionary):
    """Raw generator labels only; no parent targets or target-unit statistics."""
    trees=[];recorded=set()
    for index in range(24):
        rng=np.random.default_rng(int(seed)+index*104729)
        sample=rng.choice(generation,max(2,len(generation)//2),replace=False)
        tree=DecisionTreeRegressor(max_depth=3,min_samples_leaf=min(24,max(2,len(sample)//8)),
                                   max_features=.75,random_state=int(seed)+index)
        tree.fit(raw[sample],raw_target[sample]);trees.append(tree)
        for _,rule,leaf in tree_paths(tree):
            if rule is None:continue
            use=leaf if dictionary=='leaf' else len(rule)>=2 if dictionary=='interaction' else True
            if use:recorded.add(rule)
    rules=sorted(recorded);R=indicators(raw,rules);support=R.mean(0)
    # Support filtering uses FIT features, never estimator labels or query rows.
    keep=(support>0)&(support<1);rules=[r for r,k in zip(rules,keep) if k]
    return trees,rules,R[:,keep],support[keep]


def local_responses(raw,trees,estimation,target):
    """Estimate leaf responses; ancestor backoff uses estimation features only."""
    output=[];backoffs=0
    for tree in trees:
        t=tree.tree_;parent=np.full(t.node_count,-1,dtype=int)
        for node in range(t.node_count):
            for child in (t.children_left[node],t.children_right[node]):
                if child>=0:parent[child]=node
        path=tree.decision_path(raw[estimation]).tocsc()
        coverage={node:path.indices[path.indptr[node]:path.indptr[node+1]].copy() for node in range(t.node_count)}
        minimum=min(4,len(estimation));mapping=np.arange(t.node_count)
        response=np.zeros(t.node_count)
        for node in range(t.node_count):
            if t.children_left[node]>=0:continue
            effective=node
            while len(coverage[effective])<minimum and parent[effective]>=0:effective=int(parent[effective])
            mapping[node]=effective;backoffs+=int(effective!=node)
            response[node]=float(np.median(target[coverage[effective]]))
        output.append(dict(response=response,effective_leaf=mapping))
    return output,backoffs


def response_coefficients(raw,trees,rules,responses):
    coefficients={};constant=0.
    for tree,response in zip(trees,responses):
        paths=tree_paths(tree)
        if not paths:constant+=float(response['response'][0])/24;continue
        for node,rule,leaf in paths:
            if not leaf:continue
            value=float(response['response'][node])/24
            if rule in rules:coefficients[rule]=coefficients.get(rule,0.)+value
            elif len(rule)==0 or indicators(raw,[rule]).all():constant+=value
    return np.r_[constant,[coefficients.get(rule,0.) for rule in rules]]


class DisjointRuleEstimator:
    def __init__(self,cfg):
        self.cfg=dict(cfg);self.residual=cfg['origin']=='residual';self.dictionary=cfg['dictionary']
        self.mode=cfg['estimation'];self.local=cfg.get('coefficients','joint')=='local'

    def _design(self,x,head):
        return np.column_stack((np.ones(len(x)),indicators(x[:,:22],head['rules'])))

    def _predict(self,x):
        x=validate(x,self.residual)
        if not self.heads:return x[:,22:].copy() if self.residual else np.broadcast_to(self.initial,(len(x),2)).copy()
        directions=[np.column_stack([self._design(x,h)@h['coef'] for h in heads]) for heads in self.heads]
        prediction=np.mean(directions,axis=0)
        if self.residual:return np.column_stack((x[:,22],np.maximum(x[:,23]+self.units[1]*prediction[:,0],1e-6)))
        return np.maximum(prediction*self.units,1e-6)

    def fit(self,x,y,selection=None,fixed=None,seed=20261002):
        with threadpool_limits(limits=1):return self._fit(x,y,selection,fixed,seed)

    def _fit(self,x,y,selection,fixed,seed):
        x=validate(x,self.residual);y=np.asarray(y,float)
        if y.shape!=(len(x),2) or not np.isfinite(y).all() or (y<=0).any():raise ValueError('Positive official FIT labels')
        maximum=int(self.cfg.get('max_steps',1) if fixed is None else fixed)
        if maximum not in (0,1):raise ValueError('Single finite solve')
        active=selection if fixed is None else None
        self.units=y.mean(0);self.initial=np.median(y,axis=0);self.heads=[];self.fit_rows=len(x)
        self.role_pairs=roles(len(x),seed);budget=len(x)//2
        raw=np.asarray(x[:,:22],np.float32)
        targets=((y[:,1]-x[:,23])/self.units[1])[:,None] if self.residual else y/self.units
        raw_targets=y[:,1:2] if self.residual else y
        curves=[];events=[];best=-np.inf;chosen=maximum;saved=None
        if active is not None:
            sx,sy=active;sx=validate(sx,self.residual);sy=np.asarray(sy,float)
            if sy.shape!=(len(sx),2) or not np.isfinite(sy).all() or (sy<=0).any():raise ValueError('Selection schema')

        def checkpoint(step,diagnostics):
            nonlocal best,chosen,saved
            p=self._predict(x)
            row=dict(step=step,training=metric(y,p),diagnostics=diagnostics,
                original_Iron_exact=bool(np.array_equal(p[:,0],x[:,22])) if self.residual else None,
                FIT_floor_fraction=float((p<=1e-6).mean()),origin=self.cfg['origin'],dictionary=self.dictionary,
                estimation=self.mode,coefficients=self.cfg['coefficients'],generator_roles_cover_all_FIT=True,
                equal_unique_coefficient_estimation_budget=budget,odd_row_generator_only=len(x)%2,
                raw_target_generator_no_parent_or_units=True)
            if active is not None:
                row['selection']=metric(sy,self._predict(sx));row['train_selection_score_gap']=row['training']['score']-row['selection']['score']
                if row['selection']['score']>best:best=row['selection']['score'];chosen=step;saved=copy.deepcopy(self.heads)
            curves.append(row)

        checkpoint(0,[])
        if maximum:
            diagnostic_rows=[]
            for direction,(generation,other) in enumerate(self.role_pairs):
                estimation=(generation if self.mode=='self' else other)[:budget].copy()
                overlap=len(np.intersect1d(generation,estimation))
                if self.mode=='disjoint' and overlap:raise RuntimeError('Generator/estimation truth overlap')
                heads=[]
                for j in range(targets.shape[1]):
                    trees,rules,R,support=generate_dictionary(raw,raw_targets[:,j],generation,
                        seed+170003*j+290021*direction,self.dictionary)
                    responses,backoff=local_responses(raw,trees,estimation,targets[estimation,j])
                    baseline=response_coefficients(raw,trees,rules,responses)
                    D=np.column_stack((np.ones(len(raw)),R));certificate=None
                    if self.local:beta=baseline.copy()
                    else:beta,certificate=sparse_absolute_solve(D[estimation],targets[estimation,j],.001)
                    head=dict(rules=rules,coef=beta,trees=trees,local_responses=responses,
                        generation_indices=generation.copy(),estimation_indices=estimation.copy(),solver=certificate,
                        local_coef=baseline.copy(),direction=direction,target=j)
                    heads.append(head)
                    if self.dictionary=='leaf':
                        reconstructed=D@baseline
                        direct=np.mean([response['response'][tree.apply(raw)] for tree,response in zip(trees,responses)],axis=0)
                        reconstruction_error=float(np.max(np.abs(reconstructed-direct)))
                        if reconstruction_error>1e-10:raise RuntimeError('Local response reconstruction failed')
                    else:reconstruction_error=None
                    diagnostic_rows.append(dict(direction=direction,target=j,rule_count=len(rules),
                        multi_field_rule_count=sum(len(r)>=2 for r in rules),
                        dictionary_sha256=digest(rules),generation_role_sha256=digest(generation),estimation_role_sha256=digest(estimation),
                        generation_rows=len(generation),estimation_rows=len(estimation),role_overlap=overlap,
                        min_support=float(support.min()) if len(support) else None,max_support=float(support.max()) if len(support) else None,
                        active_coefficient_count=int(np.count_nonzero(np.abs(beta[1:])>1e-9)),
                        coefficient_change_RMS=float(np.sqrt(np.mean((beta-baseline)**2))),
                        function_change_RMS=float(np.sqrt(np.mean((D@(beta-baseline))**2))),
                        estimation_local_MAE=float(np.mean(np.abs(D[estimation]@baseline-targets[estimation,j]))),
                        estimation_learned_MAE=float(np.mean(np.abs(D[estimation]@beta-targets[estimation,j]))),
                        local_reconstruction_error=reconstruction_error,backoff_leaf_count=backoff,solver=certificate,
                        generator_target='raw official FIT target in generator role only',unnormalized_rules=True,
                        support_backoff_features_only=True))
                self.heads.append(heads)
            events.append(dict(stage=1,full_solve_completed=True,head_diagnostics=diagnostic_rows))
            checkpoint(1,diagnostic_rows)
        if saved is not None:self.heads=saved
        self.chosen=chosen
        return dict(steps=chosen,curves=curves,stage_events=events,
            parameters=sum(len(h['coef'])+sum(3*len(r) for r in h['rules']) for heads in self.heads for h in heads),
            fixed_ignores_selection=fixed is not None,selection_labels_in_optimizer=False,
            external_weights_used=False,direct_origin_reads_baseline_slots=False,
            supplied_baseline_requires_row_excluded_FIT=self.residual,query_baseline_must_use_FIT_only_teacher=self.residual,
            dictionary_and_head_label_roles_disjoint=self.mode=='disjoint',end_to_end_honesty_theorem_claimed=False,
            no_teacher_or_data_files_read=True,one_cpu_thread=True,source='Disjoint raw-target path dictionaries and sparse original-unit residual heads')

    def predict(self,x):return self._predict(x)


def create(cfg):return DisjointRuleEstimator(cfg)


def recommended_configs():
    common=dict(method='disjoint_rule_absolute',max_steps=1)
    return [dict(common,id='D_self_leaf_time',origin='residual',dictionary='leaf',estimation='self',coefficients='joint'),
            dict(common,id='D_disjoint_leaf_time',origin='residual',dictionary='leaf',estimation='disjoint',coefficients='joint'),
            dict(common,id='D_local_leaf_time',origin='residual',dictionary='leaf',estimation='disjoint',coefficients='local'),
            dict(common,id='D_disjoint_path_time',origin='residual',dictionary='path',estimation='disjoint',coefficients='joint'),
            dict(common,id='D_disjoint_interaction_time',origin='residual',dictionary='interaction',estimation='disjoint',coefficients='joint'),
            dict(common,id='D_disjoint_path_direct',origin='direct',dictionary='path',estimation='disjoint',coefficients='joint')]
