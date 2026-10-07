"""FIT-only shared field probabilities with exact support-normalizer MH.

Fixed-width soft joint Gaussian leaves from immutable actual V21 source.
This finite variant borrows SBART shared split priors, not the full algorithm.
"""
import copy
import numpy as np
from scipy.stats import chi2
from soft_model import SoftGeometry, SoftPosteriorTrees, path_design
from posterior_model import replace, traverse, digest, validate, metric, DEFAULT, threadpool_limits, mixture_median


def probability_state(s, p):
    s = np.asarray(s, float)
    if s.shape != (p,) or not np.isfinite(s).all() or (s <= 0).any() or abs(s.sum()-1) > 1e-12:
        raise ValueError('Strictly positive normalized field state')
    return s


def support_log_normalizers(s, supports):
    return float(sum(np.log(s[np.asarray(fields, int)].sum()) for fields in supports))


def field_mh_log_ratio(old, new, supports):
    # Independent Dir(counts+alpha) proposal cancels the count/Dir factors.
    return support_log_normalizers(old, supports)-support_log_normalizers(new, supports)


class FieldGeometry(SoftGeometry):
    def __init__(self, x, max_depth=4, min_leaf=16, cut_count=16):
        super().__init__(x, max_depth, min_leaf, cut_count)
        self.p = self.x.shape[1]
        self.field_probabilities = np.full(self.p, 1/self.p)
        self.field_groups = {}

    def groups(self, options):
        if options not in self.field_groups:
            f = np.asarray([self.cuts[k][0] for k in options], int)
            fields, counts = np.unique(f, return_counts=True)
            self.field_groups[options] = (f, fields, counts)
        return self.field_groups[options]

    def cut_probabilities(self, options):
        if not options: return np.empty(0)
        s = probability_state(self.field_probabilities, self.p)
        f, fields, counts = self.groups(options)
        multiplicity = dict(zip(fields.tolist(), counts.tolist()))
        return s[f]/(s[fields].sum()*np.asarray([multiplicity[j] for j in f]))

    def log_prior(self, tree):
        value = 0.
        for path, (t, _, options) in self.states(tree).items():
            split = .95/(1+len(path))**2 if options else 0.
            value += (np.log(split)+np.log(self.cut_probabilities(options)[options.index(t[0])])) if t is not None else np.log1p(-split)
        return float(value)

    def proposals(self, tree):
        states, grow, prune = self.info(tree); out = []
        if not grow and not prune: return [(tree, 1.)]
        pg = .5 if grow and prune else float(bool(grow))
        for path in grow:
            options = states[path][2]
            for cut, q in zip(options, self.cut_probabilities(options)):
                out.append((replace(tree, path, (cut, None, None)), float(pg/len(grow)*q)))
        for path in prune: out.append((replace(tree, path, None), (1-pg)/len(prune)))
        return out

    def move(self, tree, residual, sigma2, tau2, rng):
        states, grow, prune = self.info(tree)
        if not grow and not prune: return tree, dict(kind='stay', accepted=False, log_acceptance_ratio=0.)
        pg = .5 if grow and prune else float(bool(grow))
        if rng.random() < pg:
            kind = 'grow'; path = grow[int(rng.integers(len(grow)))]; options = states[path][2]
            probs = self.cut_probabilities(options); index = int(rng.choice(len(options), p=probs))
            cut = options[index]; candidate = replace(tree, path, (cut, None, None))
            forward = pg/len(grow)*probs[index]
            _, new_grow, new_prune = self.info(candidate)
            pp_new = .5 if new_grow and new_prune else float(bool(new_prune))
            reverse = pp_new/len(new_prune)
        else:
            kind = 'prune'; path = prune[int(rng.integers(len(prune)))]; cut = states[path][0][0]
            candidate = replace(tree, path, None); forward = (1-pg)/len(prune)
            new_states, new_grow, new_prune = self.info(candidate)
            pg_new = .5 if new_grow and new_prune else float(bool(new_grow))
            options = new_states[path][2]
            if cut not in options: raise ValueError('Reverse supported split absent')
            reverse = pg_new/len(new_grow)*self.cut_probabilities(options)[options.index(cut)]
        ratio = (self.log_prior(candidate)+self.log_likelihood(candidate, residual, sigma2, tau2)
                 -self.log_prior(tree)-self.log_likelihood(tree, residual, sigma2, tau2)+np.log(reverse/forward))
        accepted = bool(np.log(max(float(rng.random()), np.finfo(float).tiny)) < min(0., ratio))
        return candidate if accepted else tree, dict(kind=kind, accepted=accepted, log_acceptance_ratio=float(ratio))

    def field_statistics(self, trees):
        counts = np.zeros(self.p, int); supports = []
        for tree in trees:
            for t, _, options in self.states(tree).values():
                if t is not None:
                    counts[self.cuts[t[0]][0]] += 1
                    supports.append(tuple(self.groups(options)[1].tolist()))
        return counts, supports

    def field_move(self, trees, rng):
        counts, supports = self.field_statistics(trees)
        # Fixed a=p/4; Dirichlet alpha_j=.25. No concentration search.
        candidate = rng.dirichlet(counts+.25)
        old = self.field_probabilities.copy()
        if (candidate <= 0).any() or not np.isfinite(candidate).all():
            return dict(accepted=False, finite_proposal=False, log_acceptance_ratio=None, L1_change=0.)
        ratio = field_mh_log_ratio(old, candidate, supports)
        accepted = bool(np.log(max(float(rng.random()), np.finfo(float).tiny)) < min(0., ratio))
        self.field_probabilities = candidate if accepted else old
        return dict(accepted=accepted, finite_proposal=True, log_acceptance_ratio=ratio,
                    L1_change=float(np.abs(self.field_probabilities-old).sum()))


def field_summary(s, counts):
    return dict(field_probability_entropy=float(-np.sum(s*np.log(s))/np.log(len(s))) if len(s)>1 else 0.,
                field_probability_top4_mass=float(np.sort(s)[-min(4,len(s)):].sum()),
                current_split_nodes=int(counts.sum()), current_distinct_split_fields=int((counts > 0).sum()))

class SharedChain:
    def __init__(self, x, y, settings, seed, shared=False):
        self.settings = dict(settings)
        self.center = float((y.min()+y.max())/2)
        self.width = max(float(y.max()-y.min()), 1e-9)
        target = (y-self.center)/self.width
        self.geometry = FieldGeometry(x, settings['max_depth'], settings['min_leaf'], settings['cut_count'])
        self.cuts = self.geometry.cuts
        self.scales = self.geometry.scales.copy()
        self.seed = seed
        self.shared = shared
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
        self.field_states = []
        self.draws = []
        self.sigmas = []
        self.trajectory = []
        self.burn_state_sha256 = None
        for sweep in range(1, sweeps+1):
            accepted = grows = prunes = proposed = 0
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
            fe = dict(accepted=False, finite_proposal=True, L1_change=0.)
            if shared and sweep > burn:
                fe = self.geometry.field_move(trees, rng)
            counts, _ = self.geometry.field_statistics(trees)
            if sweep == burn:
                self.burn_state_sha256 = digest((trees, values, bandwidths, sigma2, rng.bit_generator.state, self.geometry.field_probabilities))
            if sweep > burn and (sweep-burn) % thin == 0:
                self.field_states.append(self.geometry.field_probabilities.copy())
                self.draws.append(copy.deepcopy((trees, values, bandwidths)))
                self.sigmas.append(float(np.sqrt(sigma2)))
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
                sigma_original_units=float(np.sqrt(sigma2)*self.width),
                FIT_MAE_original_units=float(np.mean(np.abs(target-total))*self.width),
                FIT_function_change_RMS=float(np.sqrt(np.mean((total-old_total)**2))*self.width),
                partial_sum_max_error=gap, bandwidth_learning_active=False, field_learning_active=shared and sweep > burn,
                retained_draws=len(self.draws)))
        if len(self.draws) != retain:
            raise RuntimeError('Incomplete bank')
        self.final_field_probabilities = self.geometry.field_probabilities.copy()
        self.final_counts = counts.copy()
        self.bank_sha256 = digest((self.cuts, self.scales, self.draws, self.sigmas, self.center, self.width, self.field_states))
        self.prior = dict(leaf_variance=leaf_variance, nu=nu, lambda_=lam, bandwidth_mean=.1,
            field_adaptation_after_shared_burn=True, dirichlet_alpha_per_field=.25, availability_normalizers_MH_corrected=True, FIT_calibrated_prior=True,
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
        if decoder == 'predictive_median': return mixture_median(f, np.asarray(self.sigmas)*self.width)
        raise ValueError('Fixed decoder schema')


class SharedPosteriorTrees(SoftPosteriorTrees):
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
                c = SharedChain(x[:, :22], targets[:, j], self.settings, seed+j*170003,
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
                    soft_leaves_jointly_correlated=True, bandwidth_learning_after_shared_burn=False, field_learning_after_shared_burn=True,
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


def create(cfg): return SharedPosteriorTrees(cfg)


def recommended_configs():
    base = dict(method='shared_field_posterior', max_steps=1, bandwidth='fixed')
    return [dict(base, id='F_time_uniform', origin='residual', decoder='mean', fields='uniform'),
            dict(base, id='F_time_shared', origin='residual', decoder='mean', fields='shared_after_burn'),
            dict(base, id='F_time_last', origin='residual', decoder='last', fields='shared_after_burn'),
            dict(base, id='F_direct_uniform', origin='direct', decoder='mean', fields='uniform'),
            dict(base, id='F_direct_shared', origin='direct', decoder='mean', fields='shared_after_burn')]
