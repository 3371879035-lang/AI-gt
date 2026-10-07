# Normal-exponential median posterior treatment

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
