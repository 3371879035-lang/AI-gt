"""Locally grown mirrored hinge graphs, global refit, hierarchical deletion.

Independent bounded MARS-inspired implementation, not the original software.
All search and fitting uses FIT only. The caller owns teacher/data provenance.
"""
import os
for _var in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_var] = '1'
import copy
import numpy as np
from threadpoolctl import threadpool_limits


def metric(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    w = np.abs(y-p).sum(0) / np.maximum(np.abs(y).sum(0), 1e-12)
    return {'wmape_iron': float(w[0]), 'wmape_time': float(w[1]),
            'score': float(100-50*w.sum())}


class _Graph:
    def __init__(self, z, target, cfg):
        self.z, self.target, self.cfg = z, target, cfg
        self.nodes = []
        self.next_uid = 0
        self.events = []
        self.fit_count = 0
        self.coef, self.objective = self.refit([])

    @staticmethod
    def factor(z, factors):
        value = np.ones(len(z))
        for field, knot, sign in factors:
            value *= np.maximum(sign*(z[:, field]-knot), 0.)
        return value

    def design(self, z, nodes=None):
        nodes = self.nodes if nodes is None else nodes
        columns = [np.ones(len(z)), *z.T]
        columns += [self.factor(z, n['factors']) / n['scale'] for n in nodes]
        return np.column_stack(columns)

    def refit(self, nodes):
        a = self.design(self.z, nodes)
        ridge = float(self.cfg.get('ridge', 1e-5))
        regularizer = np.eye(a.shape[1])*ridge
        regularizer[0, 0] = 0.
        gram = a.T @ a / len(a) + regularizer
        rhs = a.T @ self.target / len(a)
        try:
            coef = np.linalg.solve(gram, rhs)
        except np.linalg.LinAlgError:
            coef = np.linalg.lstsq(gram, rhs, rcond=1e-11)[0]
        residual = self.target-a@coef
        objective = float(np.mean(residual**2) + ridge*np.sum(coef[1:]**2)
                          + float(self.cfg.get('term_penalty', 1e-5))*len(nodes))
        self.fit_count += 1
        return coef, objective

    def predict(self, z):
        return self.design(z) @ self.coef

    def candidates(self):
        residual = self.target-self.predict(self.z)
        parents = [{'uid': -1, 'factors': (), 'scale': 1.}]
        eligible = [n for n in self.nodes if len(n['factors']) < self.cfg.get('max_order', 3)]
        # A bounded FIT-only parent screen; not an exhaustive original MARS search.
        rank = sorted(eligible, key=lambda n: -np.mean(np.abs(
            self.factor(self.z, n['factors'])[:, None]*residual)))
        parents += rank[:int(self.cfg.get('parent_cap', 6))]
        proposals = []
        fingerprints = {tuple(n['factors']) for n in self.nodes}
        minimum = max(6, int(np.ceil(len(self.z)*float(self.cfg.get('min_support', .025)))))
        q = np.linspace(.12, .88, int(self.cfg.get('knot_candidates', 7)))
        for parent in parents:
            b = self.factor(self.z, parent['factors'])/parent['scale']
            support = b > 1e-10
            if support.sum() < 2*minimum:
                continue
            used = {f[0] for f in parent['factors']}
            for field in range(self.z.shape[1]):
                if field in used:
                    continue
                values = self.z[support, field]
                knots = np.unique(np.quantile(values, q))
                for knot in knots:
                    left = support & (self.z[:, field] < knot)
                    right = support & (self.z[:, field] > knot)
                    if min(left.sum(), right.sum()) < minimum:
                        continue
                    factors = [parent['factors']+((field, float(knot), sign),) for sign in (1, -1)]
                    if any(f in fingerprints for f in factors):
                        continue
                    h = np.column_stack([b*np.maximum(sign*(self.z[:, field]-knot), 0.) for sign in (1, -1)])
                    scale = np.maximum(h.std(0), 1e-8)
                    h = (h-h.mean(0))/scale
                    score = float(np.sum((h.T@residual)**2 /
                                         np.maximum(np.sum(h*h, axis=0)[:, None], 1e-12)))
                    pair = [{'uid': self.next_uid+k, 'parent': parent['uid'],
                             'factors': factors[k], 'scale': float(parent['scale']*scale[k]),
                             'support_left': int(left.sum()), 'support_right': int(right.sum())}
                            for k in range(2)]
                    proposals.append((score, pair))
        proposals.sort(key=lambda item: -item[0])
        return proposals[:int(self.cfg.get('global_shortlist', 3))]

    def deletion_group(self, uid):
        remove = {uid}
        changed = True
        while changed:
            changed = False
            for node in self.nodes:
                if node['parent'] in remove and node['uid'] not in remove:
                    remove.add(node['uid']); changed = True
        return remove

    def prune(self):
        # Real global refits of screened parent-closure deletion groups.
        # Maximum deletion rounds is a fixed FIT-only computation budget.
        for _ in range(int(self.cfg.get('prune_rounds', 3))):
            if not self.nodes:
                break
            importance = np.sum(np.abs(self.coef[1+self.z.shape[1]:]), axis=1)
            order = np.argsort(importance)[:int(self.cfg.get('prune_shortlist', 6))]
            best = None
            tested_groups = set()
            for index in order:
                group = frozenset(self.deletion_group(self.nodes[int(index)]['uid']))
                if group in tested_groups:
                    continue
                tested_groups.add(group)
                kept = [n for n in self.nodes if n['uid'] not in group]
                coef, objective = self.refit(kept)
                self.events.append({'event': 'deletion_compared', 'removed': sorted(group),
                                    'before': self.objective, 'after': objective})
                if objective < self.objective-1e-12 and (best is None or objective < best[2]):
                    best = kept, coef, objective, sorted(group)
            if best is None:
                break
            self.nodes, self.coef, self.objective, removed = best
            self.events.append({'event': 'deleted', 'removed': removed, 'objective': self.objective})

    def advance(self):
        best = None
        for _, pair in self.candidates():
            nodes = self.nodes+pair
            coef, objective = self.refit(nodes)
            self.events.append({'event': 'growth_compared', 'factors': [n['factors'] for n in pair],
                                'objective': objective})
            if objective < self.objective-1e-12 and (best is None or objective < best[2]):
                best = nodes, coef, objective
        if best is not None:
            self.nodes, self.coef, self.objective = best
            self.next_uid += 2
            self.events.append({'event': 'grew', 'active_terms': len(self.nodes), 'objective': self.objective})
        self.prune()

    def frozen(self):
        return {'nodes': copy.deepcopy(self.nodes), 'coef': self.coef.copy(),
                'objective': self.objective, 'next_uid': self.next_uid}

    def restore(self, state):
        self.nodes = copy.deepcopy(state['nodes']); self.coef = state['coef'].copy()
        self.objective = state['objective']; self.next_uid = state['next_uid']


class AdaptiveHinge:
    def __init__(self, cfg):
        self.cfg = dict(cfg)
        self.kind = self.cfg.get('kind', 'shared_direct')
        if self.kind not in ('linear_direct', 'shared_direct', 'task_direct', 'rate_time', 'residual'):
            raise ValueError('Unknown adaptive hinge origin')
        if not 0 <= int(self.cfg.get('max_steps', 12)) <= 24:
            raise ValueError('Growth budget must be within 0..24')
        if not 1 <= int(self.cfg.get('max_order', 3)) <= 3:
            raise ValueError('Interaction order must be within 1..3')

    def _raw(self, x):
        x = np.asarray(x)
        if x.ndim != 2 or x.shape[1] != 24:
            raise ValueError('Expected 22 raw fields plus two caller-bound T2 slots')
        return np.asarray(x[:, :22], float)

    def _transform(self, x):
        raw = self._raw(x)
        raw = np.where(np.isfinite(raw), raw, self.impute)
        return np.clip((raw-self.center)/self.scale, -8., 8.)

    def _base(self, x):
        base = np.asarray(x)[:, 22:24]
        if not np.isfinite(base).all() or (base <= 0).any():
            raise ValueError('Residual origin requires finite positive caller-bound lawful T2')
        return base

    def _decode(self, x, z, zero=False):
        if self.kind == 'residual' and zero:
            return self._base(x).copy()
        latent = np.column_stack([g.predict(z) for g in self.graphs])
        if latent.shape[1] != 2:
            raise RuntimeError('Invalid two-head graph')
        if self.kind == 'residual':
            pred = self._base(x)*np.exp(np.clip(latent, -5., 5.))
        elif self.kind == 'rate_time':
            rate = self.rate_unit*np.exp(np.clip(latent[:, 0], -5., 5.))
            duration = self.units[1]*np.exp(np.clip(latent[:, 1], -5., 5.))
            pred = np.column_stack((rate*duration, duration))
        else:
            pred = self.units*np.exp(np.clip(latent, -5., 5.))
        if not np.isfinite(pred).all() or (pred <= 0).any():
            raise FloatingPointError('Nonfinite/negative positive-link decode')
        return pred

    def fit(self, x, y, selection=None, fixed=None, seed=0):
        if fixed is not None:
            selection = None  # Deliberately before even unpacking malformed selection.
        with threadpool_limits(limits=1):
            return self._fit(x, y, selection, fixed, seed)

    def _fit(self, x, y, selection, fixed, seed):
        raw = self._raw(x); y = np.asarray(y, float)
        if y.shape != (len(raw), 2) or not np.isfinite(y).all() or (y <= 0).any():
            raise ValueError('FIT labels must be finite positive n-by-two')
        safe = np.where(np.isfinite(raw), raw, np.nan)
        self.impute = np.nanmedian(safe, axis=0)
        self.impute = np.where(np.isfinite(self.impute), self.impute, 0.)
        clean = np.where(np.isfinite(raw), raw, self.impute)
        self.center = clean.mean(0); self.scale = np.maximum(clean.std(0), 1e-8)
        self.units = y.mean(0); self.rate_unit = float(np.mean(y[:, 0]/y[:, 1]))
        z = self._transform(x)
        if self.kind == 'residual':
            target = np.log(y / np.asarray(self._base(x), float))
        elif self.kind == 'rate_time':
            target = np.column_stack((np.log((y[:, 0]/y[:, 1])/self.rate_unit),
                                      np.log(y[:, 1]/self.units[1])))
        else:
            target = np.log(y/self.units)
        if self.kind in ('task_direct', 'rate_time'):
            self.graphs = [_Graph(z, target[:, [head]], self.cfg) for head in range(2)]
        else:
            self.graphs = [_Graph(z, target, self.cfg)]
        budget = int(self.cfg.get('max_steps', 12))
        if fixed is not None:
            budget = int(fixed)
            if budget < 0 or budget > int(self.cfg.get('max_steps', 12)):
                raise ValueError('Frozen checkpoint exceeds recipe budget')
        if self.kind == 'linear_direct':
            budget = 0
        if selection is not None:
            sx, sy = selection; sz = self._transform(sx); sy = np.asarray(sy, float)
        states, curves = [], []
        for step in range(budget+1):
            if step:
                for graph in self.graphs:
                    graph.advance()
            zero = self.kind == 'residual' and step == 0
            train = metric(y, self._decode(x, z, zero))
            valid = None if selection is None else metric(sy, self._decode(sx, sz, zero))
            states.append([g.frozen() for g in self.graphs])
            curves.append({'step': step, 'training': train, 'selection': valid,
                           'active_hinges': [len(g.nodes) for g in self.graphs],
                           'max_active_order': [max([len(n['factors']) for n in g.nodes], default=0) for g in self.graphs],
                           'fit_penalized_objective': [g.objective for g in self.graphs],
                           'deleted_terms': [sum(len(e['removed']) for e in g.events if e['event']=='deleted') for g in self.graphs],
                           'global_refits': sum(g.fit_count for g in self.graphs)})
        chosen = budget if fixed is not None or selection is None else int(np.argmax([
            c['selection']['score'] for c in curves]))
        self.steps = chosen
        self.search_trace = [copy.deepcopy(g.events) for g in self.graphs]
        for graph, state in zip(self.graphs, states[chosen]):
            graph.restore(state)
            # Prediction artifact retains no FIT rows or labels.
            graph.z = None; graph.target = None
        self.parameters = {'kind': self.kind, 'thread_limit': 1, 'chosen_steps': chosen,
                           'complete_fit_budget': budget, 'nodes': [copy.deepcopy(g.nodes) for g in self.graphs],
                           'coefficient_count': sum(g.coef.size for g in self.graphs),
                           'fit_only_search': True, 'selection_role': 'completed-path checkpoint only',
                           'objective': 'penalized normalized log squared error; physical WMAPE diagnostics only',
                           'provenance_requirement': 'Caller must establish actual row-excluded T2 inputs for residual origin',
                           'seed_role': 'Deterministic graph algorithm, no independent duplicate-seed claim'}
        return {'steps': chosen, 'curves': curves, 'parameters': self.parameters,
                'direct_origin_reads_baseline_slots': self.kind == 'residual',
                'fixed_ignores_selection': fixed is not None,
                'selection_labels_in_optimizer': False,
                'supplied_baseline_requires_row_excluded_FIT': self.kind == 'residual'}

    def predict(self, x):
        with threadpool_limits(limits=1):
            return self._decode(x, self._transform(x), self.kind == 'residual' and self.steps == 0)


def create(cfg):
    return AdaptiveHinge(cfg)


def recommended_configs():
    common = {'max_steps': 12, 'max_order': 3, 'knot_candidates': 7,
              'parent_cap': 6, 'global_shortlist': 3, 'prune_shortlist': 6,
              'prune_rounds': 3, 'ridge': 1e-5, 'term_penalty': 1e-5}
    return [dict(common, id=name, kind=kind) for name, kind in (
        ('A_linear_direct', 'linear_direct'), ('A_shared_direct', 'shared_direct'),
        ('A_task_direct', 'task_direct'), ('A_rate_time', 'rate_time'),
        ('A_residual', 'residual'))]
