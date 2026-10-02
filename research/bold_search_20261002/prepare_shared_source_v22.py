"""Create an independently checked finite shared-field source, never alter V21."""
from common import ROOT, sha
import shutil

old = ROOT/'soft_origin_v21/snapshot'
dest = ROOT/'shared_split_v22'
if dest.exists(): raise FileExistsError('Do not overwrite prepared source')
dest.mkdir()
for name in ('soft_model.py','posterior_model.py'):
    shutil.copy2(old/name, dest/name)
prefix = '''"""FIT-only shared field probabilities with exact support-normalizer MH.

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

'''
original = (old/'soft_model.py').read_text(encoding='utf8')
chain = original[original.index('class SoftChain:'):original.index('class SoftPosteriorTrees:')]
chain = chain.replace('class SoftChain:', 'class SharedChain:').replace('adaptive=False', "shared=False")
chain = chain.replace('SoftGeometry(', 'FieldGeometry(').replace('self.adaptive = adaptive', 'self.shared = shared')
chain = chain.replace('self.draws = []', 'self.field_states = []\n        self.draws = []')
chain = chain.replace('accepted = grows = prunes = proposed = bandwidth_accepted = bandwidth_proposed = 0', 'accepted = grows = prunes = proposed = 0')
a = chain.index('                # Shared actual fixed-width burn-in')
b = chain.index('                bandwidths[j] =', a)
chain = chain[:a]+chain[b:]
anchor = '            if sweep == burn:'
chain = chain.replace(anchor, '''            fe = dict(accepted=False, finite_proposal=True, L1_change=0.)
            if shared and sweep > burn:
                fe = self.geometry.field_move(trees, rng)
            counts, _ = self.geometry.field_statistics(trees)
            if sweep == burn:''')
chain = chain.replace('bandwidths, sigma2, rng.bit_generator.state))', 'bandwidths, sigma2, rng.bit_generator.state, self.geometry.field_probabilities))')
chain = chain.replace('                self.draws.append', '                self.field_states.append(self.geometry.field_probabilities.copy())\n                self.draws.append')
chain = chain.replace('bandwidth_proposed=bandwidth_proposed, bandwidth_accepted=bandwidth_accepted,', '''bandwidth_proposed=0, bandwidth_accepted=0,
                field_proposed=int(shared and sweep > burn), field_accepted=int(fe['accepted']),
                field_probability_L1_change=fe['L1_change'],
                field_acceptance_log_ratio=fe.get('log_acceptance_ratio'),
                **field_summary(self.geometry.field_probabilities, counts),''')
chain = chain.replace('bandwidth_learning_active=adaptive and sweep > burn,', 'bandwidth_learning_active=False, field_learning_active=shared and sweep > burn,')
chain = chain.replace('        self.bank_sha256 = digest((self.cuts, self.scales, self.draws, self.sigmas, self.center, self.width))', '''        self.final_field_probabilities = self.geometry.field_probabilities.copy()
        self.final_counts = counts.copy()
        self.bank_sha256 = digest((self.cuts, self.scales, self.draws, self.sigmas, self.center, self.width, self.field_states))''')
chain = chain.replace('bandwidth_adaptation_after_shared_burn=True', 'field_adaptation_after_shared_burn=True, dirichlet_alpha_per_field=.25, availability_normalizers_MH_corrected=True')
chain = chain.replace('uniform_feasible_cut_pairs=True', 'field_then_cut_prior=True, uniform_feasible_cut_pairs=False')
# Reuse identical selection/interface/inference semantics, with explicit new chain dispatch.
wrap = original[original.index('    def _fit(', original.index('class SoftPosteriorTrees:')):original.index('\ndef create(cfg):')]
wrap = wrap.replace('c = SoftChain(', 'c = SharedChain(').replace("self.cfg['bandwidth'] == 'adaptive_after_burn'", "self.cfg['fields'] == 'shared_after_burn'")
wrap = wrap.replace('actual_bandwidth_accepts=sum', 'actual_field_accepts=sum(t[\'field_accepted\'] for t in c.trajectory),\n                    final_field_summary=field_summary(c.final_field_probabilities, c.final_counts),\n                    actual_bandwidth_accepts=sum')
wrap = wrap.replace('bandwidth_learning_after_shared_burn=True', 'bandwidth_learning_after_shared_burn=False, field_learning_after_shared_burn=True')
wrap = 'class SharedPosteriorTrees(SoftPosteriorTrees):\n'+wrap
end = '''
def create(cfg): return SharedPosteriorTrees(cfg)


def recommended_configs():
    base = dict(method='shared_field_posterior', max_steps=1, bandwidth='fixed')
    return [dict(base, id='F_time_uniform', origin='residual', decoder='mean', fields='uniform'),
            dict(base, id='F_time_shared', origin='residual', decoder='mean', fields='shared_after_burn'),
            dict(base, id='F_time_last', origin='residual', decoder='last', fields='shared_after_burn'),
            dict(base, id='F_direct_uniform', origin='direct', decoder='mean', fields='uniform'),
            dict(base, id='F_direct_shared', origin='direct', decoder='mean', fields='shared_after_burn')]
'''
(dest/'model.py').write_text(prefix+chain+wrap+end, encoding='utf8')
(dest/'METHOD.md').write_text('''# Shared field posterior (finite research only)

Borrow splitting proportions from Linero/Yang SBART section2.3 eq3 and Algorithm1 step7:
https://arxiv.org/abs/1707.09461 . This is not the full authors implementation.

Fixed tau=.1 logistic soft paths and full correlated Gaussian leaf conditional/marginal
remain exactly the V21 components. Current ensemble shares one field probability s.
For supported fields F and n_j feasible cuts, each cut receives s_j/(sum_F s * n_j).
The conditional is Dir(s;currentcounts+.25) times product_nodes 1/sum_F s.
An independent Dir(currentcounts+.25) proposal receives the exact MH ratio
sum_nodes(log Z_F(old)-log Z_F(new)). Count only current nodes, never retained draws.
Topology grow/prune uses the same weighted conditional prior and correct reverse q.
Uniform-field differs from old uniform-cut-pair, so both controls remain explicit.
Uniform and shared treatments use identical actual uniform-field burn states;
shared probabilities begin updating only afterwards. Same sweeps are not same
likelihood evaluations or posterior priors. Dirichlet alpha=.25 is fixed, no grid.

Own inner selection is only zero or one complete finite bank. Graph/step/decoder
freeze before label-blind outer, query labels absent from training/inference;
raw22 direct ignores T2 slots; residual oldIron remains exact. Original689 sealed,
development folds reused, official scores excluded. Local finite Bayesian feedback
ranks three unseen branches from actual ownfold inner outcomes; replay only observed
arms, not full arbitrary source RSI, no learned-stop/independent-world/noise-floor claim.
Finite chain has no convergence guarantee; field mass is not causal importance.
Do not publish private cuts, leaf weights, probabilities, row arrays or model files.
''', encoding='utf8')
print(str(dest))
