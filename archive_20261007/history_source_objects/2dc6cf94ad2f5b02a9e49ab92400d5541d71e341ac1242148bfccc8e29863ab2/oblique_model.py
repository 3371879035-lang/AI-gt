"""FIT-only small oblique ridge pursuit; no pretrained/external components.

Directions and natural-spline functions are genuinely re-optimized.  This is a
bounded engineering adaptation, not BPPR, SMART or Grassmann variable projection.
"""
import os
for _name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '1'
import copy
import numpy as np
from threadpoolctl import threadpool_limits


def metric(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    w = np.abs(y-p).sum(0)/np.maximum(np.abs(y).sum(0), 1e-12)
    return {'wmape_iron': float(w[0]), 'wmape_time': float(w[1]), 'score': float(100-50*w.sum())}


def _unit(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    if not np.isfinite(n) or n < 1e-12:
        return None
    v = v/n
    first = np.flatnonzero(np.abs(v) > 1e-10)
    return -v if len(first) and v[first[0]] < 0 else v


def _natural(u, knots, order=0):
    """Four natural-cubic coordinates, linear beyond both boundary knots."""
    u = np.asarray(u, float)
    if order == 0:
        first = u
    elif order == 1:
        first = np.ones_like(u)
    else:
        first = np.zeros_like(u)
    last = knots[-1]
    def d(k):
        den = max(last-k, 1e-8)
        if order == 0:
            return (np.maximum(u-k, 0)**3-np.maximum(u-last, 0)**3)/den
        if order == 1:
            return 3*(np.maximum(u-k, 0)**2-np.maximum(u-last, 0)**2)/den
        return 6*(np.maximum(u-k, 0)-np.maximum(u-last, 0))/den
    ref = d(knots[-2])
    return np.column_stack([first]+[d(k)-ref for k in knots[:-2]])


class _Pursuit:
    def __init__(self, z, target, cfg, residual=False):
        self.z, self.target, self.cfg = z, target, dict(cfg)
        self.residual = residual
        self.nodes = []
        self.events = []
        self.refit_count = 0
        self.direction_trial_count = 0
        _, vec = np.linalg.eigh(z.T@z/max(len(z), 1))
        self.pca = vec[:, ::-1]
        if residual:
            self.coef = np.zeros((1, 2))
            self.objective = self.loss(target, self.coef, np.zeros((1, 1)), 0)
        else:
            self.coef, self.objective = self.refit([])

    def make_node(self, theta):
        theta = _unit(theta)
        if theta is None:
            return None
        u = self.z@theta
        knots = np.quantile(u, [.05, .275, .5, .725, .95])
        width = float(knots[-1]-knots[0])
        if width < 1e-7:
            return None
        # Enforce a finite spacing for duplicate-heavy projected FIT values.
        gap = max(width*1e-4, 1e-6)
        for i in range(1, len(knots)):
            knots[i] = max(knots[i], knots[i-1]+gap)
        b = _natural(u, knots)
        mean = b.mean(0)
        scale = np.maximum(b.std(0), 1e-6)
        return {'theta': theta.copy(), 'knots': knots.copy(), 'mean': mean,
                'scale': scale, 'fit_projection_min': float(u.min()),
                'fit_projection_max': float(u.max())}

    def design(self, z, nodes=None):
        nodes = self.nodes if nodes is None else nodes
        columns = [np.ones((len(z), 1))]
        if not self.residual:
            columns.append(z)
        columns += [(_natural(z@n['theta'], n['knots'])-n['mean'])/n['scale'] for n in nodes]
        return np.column_stack(columns)

    def regularizer(self, nodes):
        size = 1+(0 if self.residual else self.z.shape[1])+4*len(nodes)
        reg = np.eye(size)*float(self.cfg.get('ridge', 2e-4))
        reg[0, 0] = 1e-8
        offset = 1+(0 if self.residual else self.z.shape[1])
        roughness = float(self.cfg.get('roughness', 1e-4))
        for i, node in enumerate(nodes):
            grid = np.linspace(node['knots'][0], node['knots'][-1], 17)
            d2 = _natural(grid, node['knots'], 2)/node['scale']
            reg[offset+4*i:offset+4*i+4, offset+4*i:offset+4*i+4] += roughness*(d2.T@d2)/len(grid)
        return reg

    def loss(self, residual, coef, reg, count):
        tau = float(self.cfg.get('smooth_absolute_tau', .02))
        return float(np.mean(np.sqrt(residual**2+tau**2))
                     +np.sum(coef*(reg@coef))/(2*coef.shape[1])
                     +float(self.cfg.get('term_penalty', 2e-4))*count)

    def refit(self, nodes):
        a = self.design(self.z, nodes)
        reg = self.regularizer(nodes)
        coef = np.zeros((a.shape[1], 2))
        tau = float(self.cfg.get('smooth_absolute_tau', .02))
        for q in range(2):
            c = np.zeros(a.shape[1])
            for _ in range(int(self.cfg.get('irls_passes', 4))):
                error = self.target[:, q]-a@c
                w = 1/np.sqrt(error*error+tau*tau)
                gram = a.T@(a*w[:, None])/len(a)+reg
                rhs = a.T@(w*self.target[:, q])/len(a)
                try:
                    c = np.linalg.solve(gram, rhs)
                except np.linalg.LinAlgError:
                    c = np.linalg.lstsq(gram, rhs, rcond=1e-10)[0]
            coef[:, q] = c
        self.refit_count += 1
        return coef, self.loss(self.target-a@coef, coef, reg, len(nodes))

    def predict(self, z):
        return self.design(z)@self.coef

    def initial_directions(self, step, mode):
        if mode == 'fixed_pca':
            return [self.pca[:, (step-1) % self.z.shape[1]]]
        residual = self.target-self.predict(self.z)
        correlation = self.z.T@residual/len(self.z)
        fields = np.argsort(-np.sum(correlation**2, axis=1), kind='stable')
        used = {int(np.argmax(np.abs(n['theta']))) for n in self.nodes
                if np.count_nonzero(np.abs(n['theta']) > 1e-7) == 1}
        available = [int(f) for f in fields if int(f) not in used]
        axes = [np.eye(self.z.shape[1])[f] for f in available[:2]]
        if mode == 'axis':
            return axes[:1]
        vectors = [correlation[:, 0], correlation[:, 1], self.pca[:, (step-1) % self.z.shape[1]]]+axes
        answer = []
        for v in vectors:
            u = _unit(v)
            if u is not None and not any(abs(u@old) > 1-1e-8 for old in answer):
                answer.append(u)
        return answer[:int(self.cfg.get('initial_direction_cap', 4))]

    def direction_gradient(self, index):
        node = self.nodes[index]
        offset = 1+(0 if self.residual else self.z.shape[1])+4*index
        prime = (_natural(self.z@node['theta'], node['knots'], 1)/node['scale'])@self.coef[offset:offset+4]
        error = self.predict(self.z)-self.target
        tau = float(self.cfg.get('smooth_absolute_tau', .02))
        score = error/np.sqrt(error*error+tau*tau)
        gradient = self.z.T@np.sum(score*prime, axis=1)/(len(self.z)*2)
        # Knots/normalizers are frozen only for proposing a direction gradient.
        # Every trial refits them and is accepted using the true new FIT objective.
        theta = node['theta']
        return gradient-theta*(theta@gradient)

    def optimize_direction(self, index):
        gradient = self.direction_gradient(index)
        norm = np.linalg.norm(gradient)
        if not np.isfinite(norm) or norm < 1e-10:
            return False
        theta = self.nodes[index]['theta'].copy()
        best = (self.objective, None, None)
        for step_size in (.12, .35):
            for sign in (-1., 1.):
                candidate = self.make_node(theta+sign*step_size*gradient/norm)
                if candidate is None:
                    continue
                nodes = list(self.nodes)
                nodes[index] = candidate
                coef, objective = self.refit(nodes)
                self.direction_trial_count += 1
                if objective < best[0]-1e-9:
                    best = (objective, nodes, coef)
        if best[1] is None:
            return False
        before = self.objective
        self.objective, self.nodes, self.coef = best
        angle = float(np.arccos(np.clip(abs(theta@self.nodes[index]['theta']), 0., 1.)))
        self.events.append({'event': 'direction_updated', 'node': int(index), 'objective_before': before,
                            'objective_after': self.objective, 'angle_radians': angle,
                            'theta_before': theta.tolist(), 'theta_after': self.nodes[index]['theta'].tolist()})
        return True

    def prune(self):
        if not self.nodes:
            return
        best = (self.objective, None, None, None)
        for i in range(len(self.nodes)):
            nodes = self.nodes[:i]+self.nodes[i+1:]
            coef, objective = self.refit(nodes)
            if self.residual and not nodes:
                # A zero-term residual checkpoint is exact T2, not an affine/bias retrofit.
                coef = np.zeros((1, 2))
                objective = self.loss(self.target, coef, np.zeros((1, 1)), 0)
            if objective < best[0]-1e-9:
                best = (objective, nodes, coef, i)
        if best[1] is not None:
            before = self.objective
            self.objective, self.nodes, self.coef, removed = best
            self.events.append({'event': 'pruned', 'node': int(removed), 'objective_before': before,
                                'objective_after': self.objective})

    def advance(self, step, mode):
        start = self.objective
        best = (self.objective, None, None)
        for direction in self.initial_directions(step, mode):
            node = self.make_node(direction)
            if node is None:
                continue
            nodes = self.nodes+[node]
            coef, objective = self.refit(nodes)
            if objective < best[0]-1e-9:
                best = (objective, nodes, coef)
        born = best[1] is not None
        if born:
            self.objective, self.nodes, self.coef = best
            self.events.append({'event': 'ridge_born', 'step': int(step), 'node': len(self.nodes)-1,
                                'objective_before': start, 'objective_after': self.objective,
                                'theta': self.nodes[-1]['theta'].tolist()})
        if mode not in ('axis', 'fixed_pca') and self.nodes:
            indices = range(len(self.nodes)) if mode == 'corrective' else ([len(self.nodes)-1] if born else [])
            for _ in range(int(self.cfg.get('corrective_sweeps', 2))):
                changed = [self.optimize_direction(i) for i in indices]
                if not any(changed):
                    break
        self.prune()
        self.events.append({'event': 'checkpoint', 'step': int(step), 'active_ridges': len(self.nodes),
                            'objective': self.objective, 'refit_count': self.refit_count,
                            'direction_trials': self.direction_trial_count})


class ObliqueModel:
    def __init__(self, cfg):
        self.cfg = dict(cfg)
        self.search_trace = []
        self.residual = self.cfg.get('kind') == 'residual'
        self.direct_origin_reads_baseline_slots = self.residual
        self.fixed_ignores_selection = True
        self.selection_labels_in_optimizer = False

    def raw(self, x):
        x = np.asarray(x, float)
        if x.ndim != 2 or x.shape[1] < 22 or not np.isfinite(x[:, :22]).all():
            raise ValueError('Finite raw22 input required')
        return x[:, :22]

    def transform(self, x):
        return np.clip((self.raw(x)-self.mean)/self.scale, -20., 20.)

    def base(self, x):
        x = np.asarray(x, float)
        if x.ndim != 2 or x.shape[1] < 24 or not np.isfinite(x[:, 22:24]).all() or (x[:, 22:24] <= 0).any():
            raise ValueError('Positive lawful row-excluded T2 predictions in last two columns required')
        return x[:, 22:24]

    def decode(self, z, x, graph):
        if self.residual:
            b = self.base(x)
            if not graph.nodes:
                return b.copy()
            prediction = b+self.target_scale*graph.predict(z)
        else:
            prediction = self.target_scale*graph.predict(z)
        return np.clip(prediction, self.target_scale*1e-6, self.target_scale*1e4)

    def fit(self, x, y, selection=None, fixed=None, seed=0):
        # Physical discard occurs before attempting to inspect a selection object.
        if fixed is not None:
            selection = None
        with threadpool_limits(limits=1):
            raw = self.raw(x)
            y = np.asarray(y, float)
            if y.shape != (len(raw), 2) or not np.isfinite(y).all() or (y <= 0).any() or len(y) < 8:
                raise ValueError('Positive two-target FIT labels required')
            self.mean = raw.mean(0)
            self.scale = np.maximum(raw.std(0), 1e-8)
            self.target_scale = np.maximum(y.mean(0), 1e-8)
            self.residual = self.cfg.get('kind') == 'residual'
            self.mode = self.cfg.get('mode', 'corrective')
            target = (y-self.base(x))/self.target_scale if self.residual else y/self.target_scale
            z = self.transform(x)
            graph = _Pursuit(z, target, self.cfg, self.residual)
            cap = int(self.cfg.get('max_steps', 4))
            total = int(fixed) if fixed is not None else cap
            if (fixed is not None and total != fixed) or total < 0 or total > cap or cap > 8:
                raise ValueError('Bounded integer complete checkpoints required')
            if selection is not None:
                sx, sy = selection
                sz = self.transform(sx)
                sy = np.asarray(sy, float)
                if sy.shape != (len(sz), 2) or not np.isfinite(sy).all() or (sy <= 0).any():
                    raise ValueError('Finite selection target shape required')
                if self.residual:
                    self.base(sx)
            else:
                sx = sy = sz = None
            curves = []
            best_score, best_step, best_graph = -np.inf, 0, None
            for step in range(total+1):
                if step:
                    graph.advance(step, self.mode)
                training = metric(y, self.decode(z, x, graph))
                selected = metric(sy, self.decode(sz, sx, graph)) if selection is not None else None
                curves.append({'step': step, 'training': training, 'selection': selected,
                               'fit_objective': graph.objective, 'active_ridges': len(graph.nodes),
                               'global_refits': graph.refit_count, 'direction_trials': graph.direction_trial_count})
                score = selected['score'] if selected is not None else training['score']
                if score > best_score+1e-12:
                    best_score, best_step, best_graph = score, step, copy.deepcopy(graph)
            self.search_trace = copy.deepcopy(graph.events)
            if fixed is not None or selection is None:
                self.graph, chosen = graph, total
            else:
                self.graph, chosen = best_graph, best_step
            self.selected_step = chosen
            self.parameters = {'kind': 'lawful_T2_residual' if self.residual else 'independent_original_unit_direct',
                               'mode': self.mode, 'target_coordinate': 'FIT-mean normalized original units',
                               'objective': 'finite IRLS smooth absolute error + spline roughness + coefficient/term penalty',
                               'selected_step': chosen, 'active_ridges': len(self.graph.nodes),
                               'directions': [n['theta'].tolist() for n in self.graph.nodes],
                               'knots': [n['knots'].tolist() for n in self.graph.nodes],
                               'linear_and_spline_coefficients': self.graph.coef.tolist(),
                               'fitted_parameters': int(self.graph.coef.size+sum(22+5+8 for _ in self.graph.nodes)),
                               'selection_in_optimizer': False, 'full_fit_refits': graph.refit_count,
                               'full_direction_trials': graph.direction_trial_count,
                               'direct_origin_reads_baseline_slots': self.direct_origin_reads_baseline_slots,
                               'fixed_ignores_selection': self.fixed_ignores_selection,
                               'selection_labels_in_optimizer': self.selection_labels_in_optimizer,
                               'seed_role': 'Deterministic recipe; seed is not an independent model variation'}
            # Saved model does not retain FIT/query raw rows or labels.
            self.graph.z = self.graph.target = None
            self.curves = curves
            return {'steps': int(chosen), 'curves': curves, 'parameters': self.parameters,
                    'direct_origin_reads_baseline_slots': self.direct_origin_reads_baseline_slots,
                    'fixed_ignores_selection': self.fixed_ignores_selection,
                    'selection_labels_in_optimizer': self.selection_labels_in_optimizer}

    def predict(self, x):
        with threadpool_limits(limits=1):
            z = self.transform(x)
            p = self.decode(z, x, self.graph)
            if not np.isfinite(p).all() or (p <= 0).any():
                raise FloatingPointError('Nonfinite or nonpositive output')
            return p


def create(cfg):
    return ObliqueModel(cfg)


def recommended_configs():
    base = {'max_steps': 4, 'irls_passes': 4, 'corrective_sweeps': 2,
            'initial_direction_cap': 4, 'smooth_absolute_tau': .02,
            'ridge': 2e-4, 'roughness': 1e-4, 'term_penalty': 2e-4}
    configs = []
    for ident, kind, mode, mechanism in [
        ('P_axis_direct', 'direct', 'axis', 'FIT-selected axes; identical natural spline and coefficient solver'),
        ('P_fixed_pca_direct', 'direct', 'fixed_pca', 'FIT PCA directions fixed; identical spline capacity'),
        ('P_learned_stagewise', 'direct', 'stagewise', 'New oblique ridge optimized; previous directions frozen'),
        ('P_learned_corrective', 'direct', 'corrective', 'Previous/new oblique directions and all coefficients revisited'),
        ('P_T2_residual', 'residual', 'corrective', 'Lawful T2 original-unit offset with genuine learned oblique ridges')]:
        configs.append(dict(base, id=ident, kind=kind, mode=mode, mechanism=mechanism))
    return configs
