"""FIT-only median normal-exponential likelihood in joint soft posterior trees.

Finite adapted sampler; not complete BART/SBART, convergence or calibrated uncertainty.
Global row latents update after all partial residuals, never using query labels.
"""
import copy
import numpy as np
from scipy.linalg import solve_triangular
from field_model import FieldGeometry, field_summary
from soft_model import SoftPosteriorTrees, path_design
from posterior_model import traverse, digest, validate, metric
from rank_model import RankPosteriorTrees
from primitives import weighted_joint, latent_draw, scale_conditional, laplace_mixture_median


class WeightedGeometry(FieldGeometry):
    def log_likelihood(self, tree, residual, sigma2, tau2):
        W, _ = self.design(tree, self.bandwidth)
        return weighted_joint(W, residual, self.variance, tau2)[2]

    def leaf_draw(self, tree, residual, sigma2, tau2, rng):
        W, paths = self.design(tree, self.bandwidth)
        mean, L, _ = weighted_joint(W, residual, self.variance, tau2)
        sample = mean+solve_triangular(L.T, rng.normal(size=len(paths)), lower=False, check_finite=False)
        P = L@L.T
        diagonal = np.diag(np.diag(P))
        self.last_joint_diagnostics = dict(joint_precision_offdiag_ratio=float(np.linalg.norm(P-diagonal)/np.linalg.norm(P)),
            minimum_soft_effective_support=float(np.min(W.sum(0)**2/np.maximum((W*W).sum(0), np.finfo(float).tiny))))
        return dict(zip(paths, sample.tolist())), W@sample


class QuantileChain:
    def __init__(self, x, y, settings, seed, shared=False):
        self.settings = dict(settings)
        self.center = float((y.min()+y.max())/2)
        self.width = max(float(y.max()-y.min()), 1e-9)
        target = (y-self.center)/self.width
        self.geometry = WeightedGeometry(x, settings['max_depth'], settings['min_leaf'], settings['cut_count'])
        self.cuts = self.geometry.cuts
        self.scales = self.geometry.scales.copy()
        self.seed = seed
        self.shared = shared
        m = settings['trees']
        leaf_variance = (.5/(2*np.sqrt(m)))**2
        if shared: raise ValueError('New finite likelihood uses uniform field state')
        a0 = 3.
        sigmahat = max(float(np.mean(np.abs(target-np.median(target))))/2, 1e-8)
        b0 = (a0-1)*sigmahat
        rng = np.random.default_rng(seed)
        sigma = sigmahat
        latent = np.full(len(x), sigma)
        trees = [None]*m
        values = [{(): 0.} for _ in trees]
        bandwidths = [.1]*m
        parts = np.zeros((m, len(x)))
        total = parts.sum(0)
        burn = settings['burn']
        retain = settings['retain']
        thin = settings['thin']
        sweeps = burn + retain*thin
        self.field_states = []
        self.draws = []
        self.sigmas = []
        self.latent_states = []
        self.trajectory = []
        self.burn_state_sha256 = None
        for sweep in range(1, sweeps+1):
            accepted = grows = prunes = proposed = 0
            old_total = total.copy()
            old_latent = latent.copy()
            old_sigma = sigma
            self.geometry.variance = 8*sigma*latent
            offdiag = []
            support = []
            for j in range(m):
                partial = target - (total-parts[j])
                self.geometry.bandwidth = bandwidths[j]
                trees[j], event = self.geometry.move(trees[j], partial, 8*sigma*sigma, leaf_variance, rng)
                proposed += int(event['kind'] != 'stay')
                accepted += int(event['accepted'])
                grows += int(event['accepted'] and event['kind'] == 'grow')
                prunes += int(event['accepted'] and event['kind'] == 'prune')
                bandwidths[j] = self.geometry.bandwidth
                values[j], new = self.geometry.leaf_draw(trees[j], partial, 8*sigma*sigma, leaf_variance, rng)
                offdiag.append(self.geometry.last_joint_diagnostics['joint_precision_offdiag_ratio'])
                support.append(self.geometry.last_joint_diagnostics['minimum_soft_effective_support'])
                total += new-parts[j]
                parts[j] = new
            gap = float(np.max(np.abs(total-parts.sum(0))))
            if gap > 1e-10:
                raise RuntimeError('Partial sum invariant lost')
            residual = target-total
            latent = latent_draw(residual, sigma, rng)
            shape, rate = scale_conditional(residual, latent, a0, b0)
            sigma = float(rate/rng.gamma(shape))
            if not np.isfinite(sigma) or sigma <= 0:
                raise RuntimeError('Scale draw invalid')
            fe = dict(accepted=False, finite_proposal=True, L1_change=0.)
            if shared and sweep > burn:
                fe = self.geometry.field_move(trees, rng)
            counts, _ = self.geometry.field_statistics(trees)
            if sweep == burn:
                self.burn_state_sha256 = digest((trees, values, bandwidths, sigma, latent, rng.bit_generator.state, self.geometry.field_probabilities))
            if sweep > burn and (sweep-burn) % thin == 0:
                self.field_states.append(self.geometry.field_probabilities.copy())
                self.draws.append(copy.deepcopy((trees, values, bandwidths)))
                self.sigmas.append(float(2*sigma))
                self.latent_states.append(latent.copy())
            self.trajectory.append(dict(sweep=sweep, accepted_moves=accepted, proposed_moves=proposed,
                actual_grows=grows, actual_prunes=prunes,
                leaf_count=sum(t is None for tree in trees for _, t in traverse(tree)),
                bandwidth_proposed=0, bandwidth_accepted=0,
                field_proposed=int(shared and sweep > burn), field_accepted=int(fe['accepted']),
                field_probability_L1_change=fe['L1_change'],
                field_acceptance_log_ratio=fe.get('log_acceptance_ratio'),
                **field_summary(self.geometry.field_probabilities, counts),
                bandwidth_min=float(min(bandwidths)), bandwidth_mean=float(np.mean(bandwidths)), bandwidth_max=float(max(bandwidths)),
                mean_joint_precision_offdiag_ratio=float(np.mean(offdiag)), minimum_soft_effective_support=float(min(support)),
                sigma_original_units=float(np.sqrt(8)*sigma*self.width),
                laplace_scale_original_units=float(2*sigma*self.width),
                conditional_sigma_normalized=float(sigma),
                sigma_absolute_change=float(abs(sigma-old_sigma)),
                latent_min=float(latent.min()), latent_median=float(np.median(latent)), latent_max=float(latent.max()),
                latent_L1_mean_change=float(np.abs(latent-old_latent).mean()),
                latent_state_sha256=digest(latent),
                FIT_Laplace_NLL_normalized=float(np.mean(np.abs(residual)/(2*sigma)+np.log(4*sigma))),
                sigma_conditional_shape=float(shape), sigma_conditional_rate=float(rate),
                FIT_MAE_original_units=float(np.mean(np.abs(target-total))*self.width),
                FIT_function_change_RMS=float(np.sqrt(np.mean((total-old_total)**2))*self.width),
                partial_sum_max_error=gap, bandwidth_learning_active=False, field_learning_active=shared and sweep > burn,
                retained_draws=len(self.draws)))
        if len(self.draws) != retain:
            raise RuntimeError('Incomplete bank')
        self.final_field_probabilities = self.geometry.field_probabilities.copy()
        self.final_counts = counts.copy()
        self.bank_sha256 = digest((self.cuts, self.scales, self.draws, self.sigmas, self.center, self.width, self.field_states, self.latent_states))
        self.prior = dict(leaf_variance=leaf_variance, sigma_IG_shape=a0, sigma_IG_rate=b0,
            initial_sigma=sigmahat, initial_latents_at_prior_mean=True, initial_sigma_floor=1e-8,
            marginal_likelihood='Laplace(scale=2*sigma)', latent_conditional='GIG(.5,r*r/(8*sigma),2/sigma)',
            bandwidth_mean=.1, field_adaptation_after_shared_burn=False,
            availability_normalizers_MH_corrected=True, FIT_calibrated_prior=True,
            hard_cell_support_truncated_prior=True, field_then_cut_prior=True, uniform_feasible_cut_pairs=False)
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
        if decoder == 'predictive_median': return laplace_mixture_median(f, np.asarray(self.sigmas)*self.width)
        raise ValueError('Fixed decoder schema')


class QuantilePosteriorTrees(SoftPosteriorTrees):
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
                c = QuantileChain(x[:, :22], targets[:, j], self.settings, seed+j*170003,
                              self.cfg['fields'] == 'shared_after_burn')
                self.chains.append(c)
                f = c.functions(x[:, :22]); series = f.mean(1)
                lag = float(np.corrcoef(series[:-1], series[1:])[0, 1]) if len(series) > 2 and np.std(series) > 1e-14 else None
                diagnostics.append(dict(target=j, bank_sha256=c.bank_sha256, burn_state_sha256=c.burn_state_sha256,
                    retained_draws=len(c.draws), complete_sweeps=len(c.trajectory), sampler_settings=c.settings,
                    actual_accepted_moves=sum(t['accepted_moves'] for t in c.trajectory),
                    actual_grows=sum(t['actual_grows'] for t in c.trajectory), actual_prunes=sum(t['actual_prunes'] for t in c.trajectory),
                    actual_field_accepts=sum(t['field_accepted'] for t in c.trajectory),
                    final_field_summary=field_summary(c.final_field_probabilities, c.final_counts),
                    actual_bandwidth_accepts=sum(t['bandwidth_accepted'] for t in c.trajectory),
                    posterior_FIT_function_std_mean=float(f.std(0).mean()), mean_function_lag1=lag,
                    chain_convergence_claimed=False, irreducible_noise_floor_claimed=False,
                    soft_leaves_jointly_correlated=True, bandwidth_learning_after_shared_burn=False, field_learning_after_shared_burn=False, normal_exponential_augmented_likelihood=True, query_latents_integrated=True,
                    latent_row_updates=len(c.trajectory), actual_sigma_motion=sum(t['sigma_absolute_change'] for t in c.trajectory),
                    actual_latent_motion=sum(t['latent_L1_mean_change'] for t in c.trajectory),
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


class RankQuantileTrees(RankPosteriorTrees):
    def __init__(self,cfg):
        self.cfg=dict(cfg)
        self.inner=QuantilePosteriorTrees(cfg)
        self.residual=self.inner.residual


def create(cfg):
    return RankQuantileTrees(cfg) if cfg['coordinates']=='FIT_rank' else QuantilePosteriorTrees(cfg)


def recommended_configs():
    base=dict(method='latent_quantile_posterior',max_steps=1,bandwidth='fixed',fields='uniform')
    return [dict(base,id='Q_time_raw',origin='residual',decoder='mean',coordinates='raw'),
            dict(base,id='Q_time_rank',origin='residual',decoder='mean',coordinates='FIT_rank'),
            dict(base,id='Q_direct_rank',origin='direct',decoder='mean',coordinates='FIT_rank'),
            dict(base,id='Q_time_last',origin='residual',decoder='last',coordinates='FIT_rank'),
            dict(base,id='Q_time_median',origin='residual',decoder='predictive_median',coordinates='FIT_rank')]
