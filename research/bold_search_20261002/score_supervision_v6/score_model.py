"""FIT-only honest conditional-median forests over caller-audited T2 OOF.

The model never reads a teacher, dataset, ID, or external artifact. Columns
0..21 are official features, and columns 22..23 are caller-supplied lawful T2
predictions. The caller must establish row exclusion; this module cannot.
"""
from __future__ import annotations

import os
for _name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '1'

from dataclasses import dataclass
import numpy as np
from sklearn.tree import DecisionTreeRegressor


def metric(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    w = np.abs(y - p).sum(0) / np.abs(y).sum(0)
    return dict(wmape_iron=float(w[0]), wmape_time=float(w[1]),
                score=float(100 - 50 * w.sum()))


def validate_x(x):
    x = np.asarray(x)
    if x.ndim != 2 or x.shape[1] != 24 or not np.isfinite(x).all():
        raise ValueError('Expected finite n-by-24 official features + actual T2 means')
    if np.any(x[:, 22:] <= 0):
        raise ValueError('Supplied T2 means must be positive')
    return x


@dataclass
class HonestTree:
    tree: object
    partition_indices: np.ndarray
    estimation_indices: np.ndarray
    effective_leaf: np.ndarray
    samples_by_node: dict


def grow_tree(z, residual, rng, min_leaf):
    """Partition truth is used by the tree; other truth only estimates leaves."""
    n = len(z)
    draw = rng.permutation(n)[:max(6, int(.8 * n))]
    split = len(draw) // 2
    partition, estimation = draw[:split], draw[split:]
    assert not np.intersect1d(partition, estimation).size
    tree = DecisionTreeRegressor(criterion='absolute_error', max_depth=4,
                                 min_samples_leaf=min(min_leaf, max(2, len(partition)//3)),
                                 max_features=.5, random_state=int(rng.integers(2**31 - 1)))
    tree.fit(z[partition], residual[partition])
    # Ancestor backoff is based on estimation feature coverage only. No query
    # labels or estimation residuals select tree structure or the backoff node.
    node_count = tree.tree_.node_count
    parent = np.full(node_count, -1, dtype=int)
    for node in range(node_count):
        for child in (tree.tree_.children_left[node], tree.tree_.children_right[node]):
            if child >= 0:
                parent[child] = node
    path = tree.decision_path(z[estimation]).tocsc()
    samples = {node: estimation[path.indices[path.indptr[node]:path.indptr[node + 1]]].copy()
               for node in range(node_count)}
    effective = np.arange(node_count)
    for node in range(node_count):
        current = node
        while len(samples[current]) < min(8, len(estimation)) and parent[current] >= 0:
            current = parent[current]
        effective[node] = current
    return HonestTree(tree, partition.copy(), estimation.copy(), effective, samples)


class HonestResidualForest:
    def __init__(self, cfg):
        self.cfg = dict(cfg)
        self.method = cfg.get('method', 'honest_forest')
        self.target_scope = cfg.get('target_scope', 'time')
        if self.method not in ('t2_control', 'honest_forest') or self.target_scope not in ('time', 'both'):
            raise ValueError('Unknown forest mechanism or target scope')

    def _condition(self, x):
        x = validate_x(x)
        return np.column_stack((np.asarray(x[:, :22], float), np.log(x[:, 22:] / self.units)))

    def _standard(self, x):
        # Scaling is not necessary for axis-aligned splits, but establishes a
        # single FIT-only representation for raw fields and lawful T2 means.
        return (self._condition(x) - self.center) / self.scale

    def _median_correction(self, z, target, tree_count):
        forest = self.forests[target][:tree_count]
        leaves = [entry.effective_leaf[entry.tree.apply(z)] for entry in forest]
        order = self.residual_order[target]
        sorted_residual = self.residual[target][order]
        output = np.zeros(len(z))
        for row in range(len(z)):
            weights = np.zeros(self.fit_rows)
            for entry, nodes in zip(forest, leaves):
                support = entry.samples_by_node[int(nodes[row])]
                # Each honest estimation leaf contributes total weight 1/T.
                weights[support] += 1. / (len(forest) * len(support))
            cumulative = np.cumsum(weights[order])
            index = int(np.searchsorted(cumulative, .5 * cumulative[-1], side='left'))
            output[row] = sorted_residual[min(index, len(sorted_residual) - 1)]
        return output

    def _predict_count(self, x, tree_count):
        x = validate_x(x)
        base = x[:, 22:].copy()
        if self.method == 't2_control' or tree_count == 0:
            return base
        z = self._standard(x)
        prediction = np.asarray(base, float).copy()
        for target in self.targets:
            correction = self._median_correction(z, target, tree_count) * self.units[target]
            prediction[:, target] += correction
            prediction[:, target] = np.maximum(prediction[:, target], self.positive_floor[target])
        if not np.isfinite(prediction).all() or np.any(prediction <= 0):
            raise FloatingPointError('Forest prediction must be finite positive')
        return prediction

    def fit(self, x, y, selection=None, fixed=None, seed=0):
        x = validate_x(x)
        y = np.asarray(y, float)
        if y.shape != (len(x), 2) or len(x) < 8 or not np.isfinite(y).all() or np.any(y <= 0):
            raise ValueError('FIT must have positive finite y[n,2], n>=8')
        maximum = int(fixed if fixed is not None else self.cfg.get('max_steps', 32))
        if maximum < 0 or maximum > 32:
            raise ValueError('Forest count must be between 0 and 32')
        active_selection = None if fixed is not None else selection
        self.fit_rows = len(x)
        self.units = y.mean(0)
        self.positive_floor = y.min(0) * .05
        self.targets = [1] if self.target_scope == 'time' else [0, 1]
        self.forests = {target: [] for target in self.targets}
        self.chosen_count = 0
        self.residual = {target: (y[:, target] - x[:, 22 + target]) / self.units[target]
                         for target in self.targets}
        self.residual_order = {target: np.argsort(value, kind='stable')
                               for target, value in self.residual.items()}
        conditioned = self._condition(x)
        self.center = conditioned.mean(0)
        self.scale = np.maximum(conditioned.std(0), 1e-8)
        z = self._standard(x)
        if active_selection is not None:
            sx, sy = active_selection
            sx, sy = validate_x(sx), np.asarray(sy, float)
            if sy.shape != (len(sx), 2) or not np.isfinite(sy).all() or np.any(sy <= 0):
                raise ValueError('Invalid external selection metric arrays')
        else:
            sx = sy = None
        curves = []
        best_score = -float('inf')
        chosen = maximum

        def checkpoint(step):
            nonlocal best_score, chosen
            prediction = self._predict_count(x, step)
            row = dict(step=step, training=metric(y, prediction), parent_control=step == 0,
                       residual_active=step > 0, forest_count=step,
                       target_scope=self.target_scope, honesty_partition_estimation_disjoint=True)
            if active_selection is not None:
                row['selection'] = metric(sy, self._predict_count(sx, step))
                row['train_selection_score_gap'] = row['training']['score'] - row['selection']['score']
                if row['selection']['score'] > best_score:
                    best_score, chosen = row['selection']['score'], step
            curves.append(row)

        checkpoint(0)
        if self.method != 't2_control':
            rngs = {target: np.random.default_rng(int(seed) + 17319 + target * 100003)
                    for target in self.targets}
            min_leaf = max(10, round(.04 * int(.4 * len(x))))
            for count in range(1, maximum + 1):
                for target in self.targets:
                    self.forests[target].append(grow_tree(z, self.residual[target], rngs[target], min_leaf))
                if count % 4 == 0 or count == maximum:
                    checkpoint(count)
        else:
            chosen = 0
        self.chosen_count = chosen
        for target in self.targets:
            self.forests[target] = self.forests[target][:chosen]
        metadata = dict(steps=int(chosen), curves=curves, parameters=sum(
            entry.tree.tree_.node_count for forest in self.forests.values() for entry in forest),
            parameters_unit='retained partition tree nodes; empirical FIT residuals are nonparametric support',
            method=self.method, target_scope=self.target_scope,
            fit_rows=self.fit_rows, physical_targets=self.targets,
            selection_labels_in_optimizer=False, selection_only_selects_forest_count=True,
            fixed_ignores_selection=fixed is not None, no_teacher_or_data_files_read=True,
            baseline_provenance_checked_by_model=False,
            supplied_baseline_requires_row_excluded_FIT=True,
            query_baseline_must_use_FIT_only_teacher=True,
            honest_structure_estimation_disjoint=True,
            leaf_backoff_uses_estimation_features_only=True,
            source='self-trained original-unit residual median forest, no external weights',
            one_cpu_thread=True)
        return metadata

    def predict(self, x):
        return self._predict_count(x, self.chosen_count)


def create(cfg):
    return HonestResidualForest(cfg)


def recommended_configs():
    return [dict(id='H_actual_T2', method='t2_control', target_scope='both', max_steps=32),
            dict(id='H_time', method='honest_forest', target_scope='time', max_steps=32),
            dict(id='H_dual', method='honest_forest', target_scope='both', max_steps=32)]


# Historical magnitude forest above is copied unchanged. New score-driven
# partitions below alter only the supervision of tree splits, not leaf CDFs.
from sklearn.tree import DecisionTreeClassifier


def grow_score_tree(z, score_labels, rng, min_leaf):
    n=len(z)
    draw=rng.permutation(n)[:max(6,int(.8*n))]
    split=len(draw)//2
    partition,estimation=draw[:split],draw[split:]
    assert not np.intersect1d(partition,estimation).size
    tree=DecisionTreeClassifier(criterion='gini',max_depth=4,
                                min_samples_leaf=min(min_leaf,max(2,len(partition)//3)),
                                max_features=.5,random_state=int(rng.integers(2**31-1)))
    tree.fit(z[partition],score_labels[partition])
    node_count=tree.tree_.node_count
    parent=np.full(node_count,-1,dtype=int)
    for node in range(node_count):
        for child in (tree.tree_.children_left[node],tree.tree_.children_right[node]):
            if child>=0:
                parent[child]=node
    path=tree.decision_path(z[estimation]).tocsc()
    samples={node:estimation[path.indices[path.indptr[node]:path.indptr[node+1]]].copy() for node in range(node_count)}
    effective=np.arange(node_count)
    for node in range(node_count):
        current=node
        while len(samples[current])<min(8,len(estimation)) and parent[current]>=0:
            current=parent[current]
        effective[node]=current
    return HonestTree(tree,partition.copy(),estimation.copy(),effective,samples)


class ScorePartitionForest(HonestResidualForest):
    def __init__(self,cfg):
        self.score_method=cfg.get('method','time_sign')
        if self.score_method not in ('time_sign','joint_sign'):
            raise ValueError('Unknown score partition mechanism')
        scope='time' if self.score_method=='time_sign' else 'both'
        super().__init__(dict(cfg,method='honest_forest',target_scope=scope))
        self.cfg=dict(cfg)

    def fit(self,x,y,selection=None,fixed=None,seed=0):
        x=validate_x(x)
        y=np.asarray(y,float)
        if y.shape!=(len(x),2) or len(x)<8 or not np.isfinite(y).all() or np.any(y<=0):
            raise ValueError('FIT must have positive finite y[n,2], n>=8')
        maximum=int(fixed if fixed is not None else self.cfg.get('max_steps',32))
        if maximum<0 or maximum>32:
            raise ValueError('Forest count must be between 0 and 32')
        active_selection=None if fixed is not None else selection
        self.fit_rows=len(x)
        self.units=y.mean(0)
        self.positive_floor=y.min(0)*.05
        self.targets=[1] if self.score_method=='time_sign' else [0,1]
        self.forests={target:[] for target in self.targets}
        self.chosen_count=0
        self.residual={target:(y[:,target]-x[:,22+target])/self.units[target] for target in self.targets}
        self.residual_order={target:np.argsort(value,kind='stable') for target,value in self.residual.items()}
        conditioned=self._condition(x)
        self.center=conditioned.mean(0)
        self.scale=np.maximum(conditioned.std(0),1e-8)
        z=self._standard(x)
        if self.score_method=='time_sign':
            score_labels=(y[:,1]>x[:,23]).astype(np.int64)
            seed_target=1  # Same RNG draws as actual H_time magnitude control.
        else:
            score_labels=(y[:,0]>x[:,22]).astype(np.int64)+2*(y[:,1]>x[:,23]).astype(np.int64)
            seed_target=0
        if active_selection is not None:
            sx,sy=active_selection
            sx,sy=validate_x(sx),np.asarray(sy,float)
            if sy.shape!=(len(sx),2) or not np.isfinite(sy).all() or np.any(sy<=0):
                raise ValueError('Invalid external selection metric arrays')
        else:
            sx=sy=None
        curves=[]
        best_score=-float('inf')
        chosen=maximum

        def checkpoint(step):
            nonlocal best_score,chosen
            prediction=self._predict_count(x,step)
            unique=self.forests[self.targets[0]][:step]
            split_accuracy=[]
            impurities=[]
            for entry in unique:
                ids=entry.partition_indices
                split_accuracy.append(float(np.mean(entry.tree.predict(z[ids])==score_labels[ids])))
                impurity=entry.tree.tree_.impurity
                weights=entry.tree.tree_.n_node_samples
                leaves=entry.tree.tree_.children_left<0
                impurities.append(float((impurity[leaves]*weights[leaves]).sum()/weights[leaves].sum()))
            row=dict(step=step,training=metric(y,prediction),parent_control=step==0,
                     residual_active=step>0,forest_count=step,target_scope=self.target_scope,
                     partition_supervision=self.score_method,
                     honesty_partition_estimation_disjoint=True,
                     partition_training_class_accuracy=None if not split_accuracy else float(np.mean(split_accuracy)),
                     partition_leaf_impurity=None if not impurities else float(np.mean(impurities)),
                     empirical_median_decoder_unchanged=True,
                     output_mean_absolute_change=np.abs(prediction-x[:,22:]).mean(0).tolist())
            if active_selection is not None:
                row['selection']=metric(sy,self._predict_count(sx,step))
                row['train_selection_score_gap']=row['training']['score']-row['selection']['score']
                if row['selection']['score']>best_score:
                    best_score,chosen=row['selection']['score'],step
            curves.append(row)

        checkpoint(0)
        rng=np.random.default_rng(int(seed)+17319+seed_target*100003)
        min_leaf=max(10,round(.04*int(.4*len(x))))
        for count in range(1,maximum+1):
            entry=grow_score_tree(z,score_labels,rng,min_leaf)
            # Joint scores use one shared structure/estimation sample. Both
            # residual CDFs keep their own true original-unit outcomes.
            for target in self.targets:
                self.forests[target].append(entry)
            if count%4==0 or count==maximum:
                checkpoint(count)
        self.chosen_count=chosen
        for target in self.targets:
            self.forests[target]=self.forests[target][:chosen]
        unique_forest=self.forests[self.targets[0]]
        return dict(steps=int(chosen),curves=curves,
                    parameters=sum(entry.tree.tree_.node_count for entry in unique_forest),
                    parameters_unit='unique shared partition tree nodes; empirical FIT residual support retained',
                    method=self.score_method,target_scope=self.target_scope,fit_rows=self.fit_rows,
                    partition_labels='binary_Time_residual_sign' if self.score_method=='time_sign' else 'four_class_joint_Iron_Time_residual_sign',
                    partition_decoder_classes=np.unique(score_labels).tolist(),
                    shared_dual_partition=self.score_method=='joint_sign',
                    empirical_median_decoder_unchanged=True,physical_targets=self.targets,
                    selection_labels_in_optimizer=False,selection_only_selects_forest_count=True,
                    fixed_ignores_selection=fixed is not None,no_teacher_or_data_files_read=True,
                    baseline_provenance_checked_by_model=False,supplied_baseline_requires_row_excluded_FIT=True,
                    honesty_scope='per_tree_truth_roles_conditional_on_supplied_frozen_legal_T2_OOF',
                    end_to_end_GRF_theoretical_honesty_claimed=False,
                    query_baseline_must_use_FIT_only_teacher=True,honest_structure_estimation_disjoint=True,
                    leaf_backoff_uses_estimation_features_only=True,
                    source='honest L1 score classifier neighborhoods + original-unit median CDF',one_cpu_thread=True)


def create(cfg):
    if cfg.get('method') in ('time_sign','joint_sign'):
        return ScorePartitionForest(cfg)
    return HonestResidualForest(cfg)


def recommended_configs():
    return [dict(id='P_actual_T2',method='t2_control',target_scope='both',max_steps=32),
            dict(id='P_magnitude_time',method='honest_forest',target_scope='time',max_steps=32),
            dict(id='P_time_sign',method='time_sign',target_scope='time',max_steps=32),
            dict(id='P_joint_sign',method='joint_sign',target_scope='both',max_steps=32)]
