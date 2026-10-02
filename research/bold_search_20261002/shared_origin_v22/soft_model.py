"""Finite soft-tree backfitting with correlated joint Gaussian leaf draws.

Borrow SBART path/marginal/MH equations, not its full priors or implementation.
Hard-cell support truncation remains a declared label-free topology prior.
"""
import copy
import numpy as np
from scipy.special import expit
from scipy.linalg import cho_solve, solve_triangular
from scipy.stats import chi2
from posterior_model import (Geometry, validate, metric, digest, traverse,
                             mixture_median, DEFAULT, threadpool_limits)


def path_design(x, tree, cuts, scales, bandwidth):
    x = np.asarray(x, float)
    scales = np.asarray(scales, float)
    if not np.isfinite(bandwidth) or bandwidth <= 0 or (scales <= 0).any():
        raise ValueError('Positive finite bandwidth and FIT scales')
    columns = []
    paths = []
    def visit(t, path, mass):
        if t is None:
            columns.append(mass)
            paths.append(path)
            return
        f, cut = cuts[t[0]]
        with np.errstate(over='ignore', divide='ignore'):
            left = expit((cut - x[:, f]) / (bandwidth * scales[f]))
        visit(t[1], path + (0,), mass * left)
        visit(t[2], path + (1,), mass * (1 - left))
    visit(tree, (), np.ones(len(x)))
    W = np.column_stack(columns)
    if not np.isfinite(W).all() or np.max(np.abs(W.sum(1)-1), initial=0.) > 1e-12:
        raise ValueError('Soft leaf path mass invalid')
    return W, paths


def joint_posterior(W, residual, sigma2, leaf_variance):
    W = np.asarray(W, float)
    r = np.asarray(residual, float)
    if W.ndim != 2 or r.shape != (len(W),) or not np.isfinite(W).all() or not np.isfinite(r).all():
        raise ValueError('Joint leaf schema')
    if not np.isfinite(sigma2 + leaf_variance) or sigma2 <= 0 or leaf_variance <= 0:
        raise ValueError('Positive finite variances')
    A = np.eye(W.shape[1]) / leaf_variance + W.T @ W / sigma2
    L = np.linalg.cholesky(A)
    b = W.T @ r / sigma2
    mean = cho_solve((L, True), b, check_finite=False)
    logdet = len(r) * np.log(sigma2) + W.shape[1] * np.log(leaf_variance) + 2 * np.log(np.diag(L)).sum()
    quad = r @ r / sigma2 - b @ mean
    marginal = float(-.5 * (len(r) * np.log(2*np.pi) + logdet + quad))
    if not np.isfinite(marginal) or not np.isfinite(mean).all():
        raise RuntimeError('Invalid joint Gaussian posterior')
    return mean, L, marginal


def bandwidth_log_ratio(old, new, old_log_likelihood, new_log_likelihood, prior_mean=.1):
    if old <= 0 or new <= 0 or not np.isfinite(old + new) or prior_mean <= 0:
        raise ValueError('Positive bandwidths')
    return float(new_log_likelihood - old_log_likelihood - (new-old)/prior_mean + np.log(new/old))


class SoftGeometry(Geometry):
    def __init__(self, x, max_depth=4, min_leaf=16, cut_count=16):
        super().__init__(x, max_depth, min_leaf, cut_count)
        self.scales = np.maximum(np.ptp(self.x, axis=0), 1e-12)
        self.bandwidth = .1
        self.last_joint_diagnostics = {}

    def design(self, tree, bandwidth=None):
        return path_design(self.x, tree, self.cuts, self.scales,
                           self.bandwidth if bandwidth is None else bandwidth)

    def log_likelihood(self, tree, residual, sigma2, tau2):
        W, _ = self.design(tree)
        return joint_posterior(W, residual, sigma2, tau2)[2]

    def leaf_draw(self, tree, residual, sigma2, tau2, rng):
        W, paths = self.design(tree)
        mean, L, _ = joint_posterior(W, residual, sigma2, tau2)
        # A=L@L.T; covariance of L^{-T}z is A^{-1}, not L^{-1}L^{-T}.
        sample = mean + solve_triangular(L.T, rng.normal(size=len(paths)), lower=False, check_finite=False)
        A = L @ L.T
        off = A - np.diag(np.diag(A))
        effective = W.sum(0)**2 / np.maximum((W**2).sum(0), 1e-300)
        self.last_joint_diagnostics = dict(
            joint_precision_offdiag_ratio=float(np.linalg.norm(off)/np.linalg.norm(A)),
            minimum_soft_effective_support=float(effective.min()),
            maximum_soft_effective_support=float(effective.max()))
        return dict(zip(paths, sample.tolist())), W @ sample

    def bandwidth_move(self, tree, residual, sigma2, tau2, rng):
        old = self.bandwidth
        log_new = np.log(old) + float(rng.uniform(-1, 1))
        with np.errstate(over='ignore', under='ignore'):
            new = float(np.exp(log_new))
        if not np.isfinite(new) or new <= 0:
            return dict(accepted=False, old=old, new=old, finite_proposal=False)
        a = self.log_likelihood(tree, residual, sigma2, tau2)
        W, _ = self.design(tree, new)
        b = joint_posterior(W, residual, sigma2, tau2)[2]
        ratio = bandwidth_log_ratio(old, new, a, b)
        accepted = bool(np.log(max(float(rng.random()), np.finfo(float).tiny)) < min(0., ratio))
        self.bandwidth = new if accepted else old
        return dict(accepted=accepted, old=old, new=self.bandwidth, finite_proposal=True,
                    log_acceptance_ratio=ratio)


class SoftChain:
    def __init__(self, x, y, settings, seed, adaptive=False):
        self.settings = dict(settings)
        self.center = float((y.min()+y.max())/2)
        self.width = max(float(y.max()-y.min()), 1e-9)
        target = (y-self.center)/self.width
        self.geometry = SoftGeometry(x, settings['max_depth'], settings['min_leaf'], settings['cut_count'])
        self.cuts = self.geometry.cuts
        self.scales = self.geometry.scales.copy()
        self.seed = seed
        self.adaptive = adaptive
        m = settings['trees']
        leaf_variance = (.5/(2*np.sqrt(m)))**2
        nu = 3.
        sigmahat2 = max(float(np.var(target, ddof=1)), 1e-8)
        lam = sigmahat2 * float(chi2.ppf(.1, nu)) / nu
        rng = np.random.default_rng(seed)
        sigma2 = sigmahat2
        trees = [None]*m
        values = [{(): 0.} for _ in trees]
        bandwidths = [.1]*m
        parts = np.zeros((m, len(x)))
        total = parts.sum(0)
        burn = settings['burn']
        retain = settings['retain']
        thin = settings['thin']
        sweeps = burn + retain*thin
        self.draws = []
        self.sigmas = []
        self.trajectory = []
        self.burn_state_sha256 = None
        for sweep in range(1, sweeps+1):
            accepted = grows = prunes = proposed = bandwidth_accepted = bandwidth_proposed = 0
            old_total = total.copy()
            offdiag = []
            support = []
            for j in range(m):
                partial = target - (total-parts[j])
                self.geometry.bandwidth = bandwidths[j]
                trees[j], event = self.geometry.move(trees[j], partial, sigma2, leaf_variance, rng)
                proposed += int(event['kind'] != 'stay')
                accepted += int(event['accepted'])
                grows += int(event['accepted'] and event['kind'] == 'grow')
                prunes += int(event['accepted'] and event['kind'] == 'prune')
                # Shared actual fixed-width burn-in separates topology from smoothing treatment.
                if adaptive and sweep > burn:
                    be = self.geometry.bandwidth_move(trees[j], partial, sigma2, leaf_variance, rng)
                    bandwidth_proposed += 1
                    bandwidth_accepted += int(be['accepted'])
                bandwidths[j] = self.geometry.bandwidth
                values[j], new = self.geometry.leaf_draw(trees[j], partial, sigma2, leaf_variance, rng)
                offdiag.append(self.geometry.last_joint_diagnostics['joint_precision_offdiag_ratio'])
                support.append(self.geometry.last_joint_diagnostics['minimum_soft_effective_support'])
                total += new-parts[j]
                parts[j] = new
            gap = float(np.max(np.abs(total-parts.sum(0))))
            if gap > 1e-10:
                raise RuntimeError('Partial sum invariant lost')
            rss = float(np.sum((target-total)**2))
            sigma2 = float((nu*lam+rss)/rng.chisquare(nu+len(x)))
            if not np.isfinite(sigma2) or sigma2 <= 0:
                raise RuntimeError('Variance draw invalid')
            if sweep == burn:
                self.burn_state_sha256 = digest((trees, values, bandwidths, sigma2, rng.bit_generator.state))
            if sweep > burn and (sweep-burn) % thin == 0:
                self.draws.append(copy.deepcopy((trees, values, bandwidths)))
                self.sigmas.append(float(np.sqrt(sigma2)))
            self.trajectory.append(dict(sweep=sweep, accepted_moves=accepted, proposed_moves=proposed,
                actual_grows=grows, actual_prunes=prunes,
                leaf_count=sum(t is None for tree in trees for _, t in traverse(tree)),
                bandwidth_proposed=bandwidth_proposed, bandwidth_accepted=bandwidth_accepted,
                bandwidth_min=float(min(bandwidths)), bandwidth_mean=float(np.mean(bandwidths)), bandwidth_max=float(max(bandwidths)),
                mean_joint_precision_offdiag_ratio=float(np.mean(offdiag)), minimum_soft_effective_support=float(min(support)),
                sigma_original_units=float(np.sqrt(sigma2)*self.width),
                FIT_MAE_original_units=float(np.mean(np.abs(target-total))*self.width),
                FIT_function_change_RMS=float(np.sqrt(np.mean((total-old_total)**2))*self.width),
                partial_sum_max_error=gap, bandwidth_learning_active=adaptive and sweep > burn,
                retained_draws=len(self.draws)))
        if len(self.draws) != retain:
            raise RuntimeError('Incomplete bank')
        self.bank_sha256 = digest((self.cuts, self.scales, self.draws, self.sigmas, self.center, self.width))
        self.prior = dict(leaf_variance=leaf_variance, nu=nu, lambda_=lam, bandwidth_mean=.1,
            bandwidth_adaptation_after_shared_burn=True, FIT_calibrated_prior=True,
            hard_cell_support_truncated_prior=True, uniform_feasible_cut_pairs=True)
        del self.geometry

    def functions(self, x):
        out = []
        for trees, values, bandwidths in self.draws:
            total = np.zeros(len(x))
            for tree, v, tau in zip(trees, values, bandwidths):
                W, paths = path_design(x, tree, self.cuts, self.scales, tau)
                total += W @ np.array([v[p] for p in paths])
            out.append(total)
        return np.asarray(out)*self.width+self.center

    def decode(self, x, decoder):
        f = self.functions(x)
        if decoder == 'mean': return f.mean(0)
        if decoder == 'last': return f[-1].copy()
        if decoder == 'predictive_median': return mixture_median(f, np.asarray(self.sigmas)*self.width)
        raise ValueError('Fixed decoder schema')


class SoftPosteriorTrees:
    def __init__(self, cfg):
        self.cfg = dict(cfg)
        self.residual = cfg['origin'] == 'residual'
        self.decoder = cfg['decoder']
        self.settings = dict(DEFAULT, **cfg.get('sampler', {}))
        self.chains = []

    def predict(self, x):
        x = validate(x, self.residual)
        if not self.chains:
            return x[:, 22:].copy() if self.residual else np.broadcast_to(self.initial, (len(x), 2)).copy()
        p = np.column_stack([c.decode(x[:, :22], self.decoder) for c in self.chains])
        if self.residual: return np.column_stack((x[:, 22], np.maximum(x[:, 23]+p[:, 0], 1e-6)))
        return np.maximum(p, 1e-6)

    def fit(self, x, y, selection=None, fixed=None, seed=20261002):
        with threadpool_limits(limits=1): return self._fit(x, y, selection, fixed, seed)

    def _fit(self, x, y, selection, fixed, seed):
        x = validate(x, self.residual)
        y = np.asarray(y, float)
        if y.shape != (len(x), 2) or len(x) < 8 or not np.isfinite(y).all() or (y <= 0).any():
            raise ValueError('Official positive FIT targets')
        maximum = int(self.cfg.get('max_steps', 1) if fixed is None else fixed)
        if maximum not in (0, 1): raise ValueError('Only complete finite banks')
        active = selection if fixed is None else None
        self.chains = []
        self.initial = np.median(y, axis=0)
        curves = []
        events = []
        best = -np.inf
        saved = None
        chosen = maximum
        if active is not None:
            sx, sy = active
            sx = validate(sx, self.residual)
            sy = np.asarray(sy, float)
            if sy.shape != (len(sx), 2) or not np.isfinite(sy).all() or (sy <= 0).any():
                raise ValueError('Selection schema')
        def checkpoint(step, diagnostics):
            nonlocal best, saved, chosen
            p = self.predict(x)
            row = dict(step=step, training=metric(y, p), diagnostics=diagnostics,
                original_Iron_exact=bool(np.array_equal(p[:, 0], x[:, 22])) if self.residual else None,
                FIT_floor_fraction=float((p <= 1e-6).mean()), origin=self.cfg['origin'], decoder=self.decoder)
            if active is not None:
                row['selection'] = metric(sy, self.predict(sx))
                row['train_selection_score_gap'] = row['training']['score']-row['selection']['score']
                if row['selection']['score'] > best:
                    best = row['selection']['score']; chosen = step; saved = copy.deepcopy(self.chains)
            curves.append(row)
        checkpoint(0, [])
        if maximum:
            targets = (y[:, 1]-x[:, 23])[:, None] if self.residual else y
            diagnostics = []
            for j in range(targets.shape[1]):
                c = SoftChain(x[:, :22], targets[:, j], self.settings, seed+j*170003,
                              self.cfg['bandwidth'] == 'adaptive_after_burn')
                self.chains.append(c)
                f = c.functions(x[:, :22]); series = f.mean(1)
                lag = float(np.corrcoef(series[:-1], series[1:])[0, 1]) if len(series) > 2 and np.std(series) > 1e-14 else None
                diagnostics.append(dict(target=j, bank_sha256=c.bank_sha256, burn_state_sha256=c.burn_state_sha256,
                    retained_draws=len(c.draws), complete_sweeps=len(c.trajectory), sampler_settings=c.settings,
                    actual_accepted_moves=sum(t['accepted_moves'] for t in c.trajectory),
                    actual_grows=sum(t['actual_grows'] for t in c.trajectory), actual_prunes=sum(t['actual_prunes'] for t in c.trajectory),
                    actual_bandwidth_accepts=sum(t['bandwidth_accepted'] for t in c.trajectory),
                    posterior_FIT_function_std_mean=float(f.std(0).mean()), mean_function_lag1=lag,
                    chain_convergence_claimed=False, irreducible_noise_floor_claimed=False,
                    soft_leaves_jointly_correlated=True, bandwidth_learning_after_shared_burn=True,
                    same_bank_final_draw_FIT=metric(y, np.column_stack((x[:, 22], np.maximum(x[:, 23]+f[-1], 1e-6)))) if self.residual else None))
                events.extend(dict(target=j, **row) for row in c.trajectory)
            checkpoint(1, diagnostics)
        if saved is not None: self.chains = saved
        self.chosen = chosen
        return dict(steps=chosen, curves=curves, stage_events=events,
            parameters=sum(sum(sum(len(v) for v in values) for _, values, _ in c.draws) for c in self.chains),
            fixed_ignores_selection=fixed is not None, selection_labels_in_optimizer=False,
            external_weights_used=False, no_teacher_or_data_files_read=True, direct_origin_reads_baseline_slots=False,
            finite_chain_is_not_posterior_convergence_proof=True, one_cpu_thread=True)


def create(cfg): return SoftPosteriorTrees(cfg)


def recommended_configs():
    base = dict(method='soft_posterior_trees', max_steps=1)
    return [dict(base, id='S_time_fixed', origin='residual', decoder='mean', bandwidth='fixed'),
        dict(base, id='S_time_adaptive', origin='residual', decoder='mean', bandwidth='adaptive_after_burn'),
        dict(base, id='S_time_last', origin='residual', decoder='last', bandwidth='adaptive_after_burn'),
        dict(base, id='S_time_median', origin='residual', decoder='predictive_median', bandwidth='adaptive_after_burn'),
        dict(base, id='S_direct_adaptive', origin='direct', decoder='mean', bandwidth='adaptive_after_burn')]
