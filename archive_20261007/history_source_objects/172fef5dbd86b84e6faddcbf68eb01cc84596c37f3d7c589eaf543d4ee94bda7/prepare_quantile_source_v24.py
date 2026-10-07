"""Build readable augmented-likelihood source from actual immutable Gaussian framework."""
import shutil
from common import ROOT, read, write, sha
source=ROOT/'latent_quantile_v24'
if source.exists():raise FileExistsError('Preserve existing source')
source.mkdir()
old=ROOT/'rank_origin_v23/snapshot'
for name in ('field_model.py','soft_model.py','posterior_model.py','rank_model.py'):
    shutil.copy2(old/name,source/name)
shutil.copy2(ROOT/'latent_quantile_primitives_v24/primitives.py',source/'primitives.py')
shutil.copy2(ROOT/'latent_quantile_primitives_v24/test_primitives.py',source/'test_primitives.py')
text=(old/'field_model.py').read_text(encoding='utf8')
chain=text[text.index('class SharedChain:'):text.index('\n\nclass SharedPosteriorTrees')]
changes={
'class SharedChain:':'class QuantileChain:',
'self.geometry = FieldGeometry(x,':'self.geometry = WeightedGeometry(x,',
'''        nu = 3.
        sigmahat2 = max(float(np.var(target, ddof=1)), 1e-8)
        lam = sigmahat2 * float(chi2.ppf(.1, nu)) / nu''':'''        if shared: raise ValueError('New finite likelihood uses uniform field state')
        a0 = 3.
        sigmahat = max(float(np.mean(np.abs(target-np.median(target))))/2, 1e-8)
        b0 = (a0-1)*sigmahat''',
'        sigma2 = sigmahat2':'        sigma = sigmahat\n        latent = np.full(len(x), sigma)',
'        self.sigmas = []':'        self.sigmas = []\n        self.latent_states = []',
'            old_total = total.copy()':'            old_total = total.copy()\n            old_latent = latent.copy()\n            old_sigma = sigma\n            self.geometry.variance = 8*sigma*latent',
'partial, sigma2, leaf_variance':'partial, 8*sigma*sigma, leaf_variance',
'''            rss = float(np.sum((target-total)**2))
            sigma2 = float((nu*lam+rss)/rng.chisquare(nu+len(x)))
            if not np.isfinite(sigma2) or sigma2 <= 0:
                raise RuntimeError('Variance draw invalid')''':'''            residual = target-total
            latent = latent_draw(residual, sigma, rng)
            shape, rate = scale_conditional(residual, latent, a0, b0)
            sigma = float(rate/rng.gamma(shape))
            if not np.isfinite(sigma) or sigma <= 0:
                raise RuntimeError('Scale draw invalid')''',
'bandwidths, sigma2, rng.bit_generator.state':'bandwidths, sigma, latent, rng.bit_generator.state',
'                self.sigmas.append(float(np.sqrt(sigma2)))':'                self.sigmas.append(float(2*sigma))\n                self.latent_states.append(latent.copy())',
'sigma_original_units=float(np.sqrt(sigma2)*self.width),':'''sigma_original_units=float(np.sqrt(8)*sigma*self.width),
                laplace_scale_original_units=float(2*sigma*self.width),
                conditional_sigma_normalized=float(sigma),
                sigma_absolute_change=float(abs(sigma-old_sigma)),
                latent_min=float(latent.min()), latent_median=float(np.median(latent)), latent_max=float(latent.max()),
                latent_L1_mean_change=float(np.abs(latent-old_latent).mean()),
                latent_state_sha256=digest(latent),
                FIT_Laplace_NLL_normalized=float(np.mean(np.abs(residual)/(2*sigma)+np.log(4*sigma))),
                sigma_conditional_shape=float(shape), sigma_conditional_rate=float(rate),''',
'self.center, self.width, self.field_states))':'self.center, self.width, self.field_states, self.latent_states))',
'''        self.prior = dict(leaf_variance=leaf_variance, nu=nu, lambda_=lam, bandwidth_mean=.1,
            field_adaptation_after_shared_burn=True, dirichlet_alpha_per_field=.25, availability_normalizers_MH_corrected=True, FIT_calibrated_prior=True,
            hard_cell_support_truncated_prior=True, field_then_cut_prior=True, uniform_feasible_cut_pairs=False)''':'''        self.prior = dict(leaf_variance=leaf_variance, sigma_IG_shape=a0, sigma_IG_rate=b0,
            initial_sigma=sigmahat, initial_latents_at_prior_mean=True, initial_sigma_floor=1e-8,
            marginal_likelihood='Laplace(scale=2*sigma)', latent_conditional='GIG(.5,r*r/(8*sigma),2/sigma)',
            bandwidth_mean=.1, field_adaptation_after_shared_burn=False,
            availability_normalizers_MH_corrected=True, FIT_calibrated_prior=True,
            hard_cell_support_truncated_prior=True, field_then_cut_prior=True, uniform_feasible_cut_pairs=False)''',
"if decoder == 'predictive_median': return mixture_median(f, np.asarray(self.sigmas)*self.width)":"if decoder == 'predictive_median': return laplace_mixture_median(f, np.asarray(self.sigmas)*self.width)"
}
for before,after in changes.items():
    if before not in chain:raise ValueError('Missing actual chain anchor '+before)
    chain=chain.replace(before,after)
fit=text[text.index('class SharedPosteriorTrees'):text.index('\n\ndef create')]
fit=fit.replace('class SharedPosteriorTrees(SoftPosteriorTrees):','class QuantilePosteriorTrees(SoftPosteriorTrees):').replace('c = SharedChain(','c = QuantileChain(')
fit=fit.replace('field_learning_after_shared_burn=True','field_learning_after_shared_burn=False, normal_exponential_augmented_likelihood=True, query_latents_integrated=True,\n                    latent_row_updates=len(c.trajectory), actual_sigma_motion=sum(t[\'sigma_absolute_change\'] for t in c.trajectory),\n                    actual_latent_motion=sum(t[\'latent_L1_mean_change\'] for t in c.trajectory)')
prefix='''"""FIT-only median normal-exponential likelihood in joint soft posterior trees.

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


'''
suffix='''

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
'''
(source/'model.py').write_text(prefix+chain+'\n\n'+fit+suffix,encoding='utf8')
(source/'METHOD.md').write_text('''# Normal-exponential median posterior treatment

Only official FIT inputs and locally trained lawful parents. Global FIT row latents
and sigma are sampled after joint soft-tree backfitting. Laplace working likelihood
has scale 2 sigma. Weighted correlated leaf precision and integrated MH likelihood
use variance 8 sigma v, fixed .1 soft bandwidth, fixed uniform supported-field prior.
FIT-only a0=3, b0=2*max(mean absolute deviation from FIT median/2,1e-8).
Initial v equals sigma; finite burn64/retain64/thin2/50 trees, not convergence proof.
Mean/last/true predictive Laplace mixture median use the same actual FIT chain.
Query row latents are analytically integrated, no query labels in sampler.
Own-inner chooses 0 or completed1, then config/step freeze before blind outer.
FIT rank maps optional, fixed from FIT features, clamped query tails.
Actual raw V22 and rank V23 Gaussian controls and strong forests retained.
No external weights/data, no official scores in reward, original689 sealed.
Repeated development folds and finite related-world replay remain limitations.
Private latent row variables, rank maps and function banks are model state and
are not published. No candidate promotion based on engineering checks.
''',encoding='utf8')
print(source)
