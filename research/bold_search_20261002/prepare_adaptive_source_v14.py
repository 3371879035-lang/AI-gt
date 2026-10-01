"""Create a separate scale-aware mechanism; immutable V13 remains a control."""
import shutil
from common import ROOT,read,write,sha

old=ROOT/'neighborhood_risk_v13'
source=ROOT/'adaptive_geometry_v14'
if source.exists():raise FileExistsError('Never overwrite a new mechanism directory')
review=read(ROOT/'neighborhood_origin_v13/FEEDBACK_REVIEW.json')
if not review['all_checks_passed'] or review['completed_unique_jobs']!=50:
    raise ValueError('Actual completed V13 evidence required')
diagnostic=read(ROOT/'PARAMETER_GEOMETRY_DIAGNOSTIC.json')
if not diagnostic['FIT_only'] or not diagnostic['no_weights_updated']:
    raise ValueError('Actual FIT-only geometry evidence required')
proposal=dict(status='proposed_source_preparation_not_yet_checked_or_trained',
    actual_review_sha256=sha(ROOT/'neighborhood_origin_v13/FEEDBACK_REVIEW.json'),
    actual_geometry_diagnostic_sha256=sha(ROOT/'PARAMETER_GEOMETRY_DIAGNOSTIC.json'),
    source_primary='https://proceedings.mlr.press/v139/kwon21b/kwon21b.pdf',
    equation='Algorithm1 p2: delta=rho*T(w)^2*g/||T(w)*g||; T=diag(abs(w)+eta)',
    fixed_rho=.05,fixed_eta=.01,no_radius_or_seed_sweep=True,
    hypothesis='Euclidean SAM perturbations are dominated by old output heads. Test a parameter-scale-conditioned neighborhood and compare actual unchanged SAM controls, not more ordinary training.',
    counterhypotheses=['Adaptive scaling may suppress initially-zero new routes too strongly even with eta.',
        'The ordinary and adaptive neighborhoods do not have equal raw radius or equal predictive effect.',
        'GELU is not homogeneous: do not claim the paper scale-symmetry theorem holds for every transform here.',
        'A group-gradient diagnostic is not causal proof; development folds are reused.'],
    finite_arms=['Actual V12 ordinary controls','Actual V13 SAM controls',
                 'ASAM original topology','ASAM expanded field state','ASAM hidden residual block after actual feedback'],
    required_checks=['Analytic anisotropic quadratic and normalized radius',
        'eta protects zero state scales; exact tensor restoration including exceptions',
        'Preserve unchanged ordinary full curves and SAM numerical trajectories (exclude timing fields only)',
        'Same actual own-FIT capsule; no query labels; original Iron fixed; fixed checkpoint before blind outer'],
    implemented=False,training_started=False,scientific_promotion=False,official_score_used=False)
write(ROOT/'ADAPTIVE_GEOMETRY_PROPOSAL.json',proposal)
source.mkdir()
for name in ('warm_model.py','honest_model.py','test_warm.py'):
    shutil.copy2(old/name,source/name)
text=(old/'model.py').read_text(encoding='utf8')
changes={
    "mode not in ('sam', 'two_step')":"mode not in ('sam', 'two_step', 'asam')",
    "if mode == 'sam':":"if mode in ('sam', 'asam'):",
    "        originals = [p.detach().clone() for p in params]":"        originals = [p.detach().clone() for p in params]\n        scales = [(p.detach().abs()+.01) if mode=='asam' else torch.ones_like(p) for p in params]\n        geometry_norm = torch.sqrt(sum((scale.double()*p.grad.detach().double()).square().sum() for p,scale in zip(params,scales) if p.grad is not None))",
    "                    for p in params:\n                        if p.grad is not None:\n                            delta = p.grad.detach() * (rho / float(norm))":"                    for p, scale in zip(params,scales):\n                        if p.grad is not None:\n                            delta = scale.square()*p.grad.detach() * (rho / float(geometry_norm))",
    "    return dict(first_loss=":"    normalized_neighborhood_radius = perturbation_norm if mode!='asam' else (rho if float(geometry_norm)>0 else 0.)\n    return dict(normalized_neighborhood_radius=normalized_neighborhood_radius,first_loss=",
    "self.risk not in ('sam', 'two_step')":"self.risk not in ('sam', 'two_step', 'asam')",
    "'second_gradient_norm_before_clip', 'perturbation_norm')":"'second_gradient_norm_before_clip', 'perturbation_norm','normalized_neighborhood_radius')",
}
for a,b in changes.items():
    if a not in text:raise ValueError('Scale-aware source anchor missing: '+a)
    text=text.replace(a,b)
# New source only: old V13 SAM controls import the immutable original file.
text=text.replace('Fixed-radius, first-order SAM','Scale-conditioned, first-order ASAM')
(source/'model.py').write_text(text,encoding='utf8')
(source/'test_model.py').write_text((old/'test_model.py').read_text(encoding='utf8'),encoding='utf8')
(source/'METHOD.md').write_text('''# Scale-conditioned neighborhood risk

Primary ASAM paper, Algorithm 1 p=2 and section3 stabilization:
https://proceedings.mlr.press/v139/kwon21b/kwon21b.pdf

Let T=diag(abs(w)+eta), eta=.01 fixed. The detached first-gradient
perturbation is delta=rho*T*T*g/||T*g|| with rho=.05 fixed, and the
second-point gradient updates exact restored weights using the same AdamW.
This is an ellipsoid in raw parameter coordinates; its normalized radius,
not raw L2 radius, is .05. Neither actual wall time nor predictive changes
are forced to equal Euclidean SAM. Original topology, field expansion and
hidden residual block are finite structural branches, not seeds or radii.

The actual V13 Euclidean SAM controls remain immutable. Compare their
predictions/checkpoints and all numerical curve fields exactly; elapsed
seconds necessarily differ between reruns and are explicitly excluded from
that numerical-trajectory check. Unchanged ordinary curves remain fully
exact. Strong actual T2/forest controls are mandatory.

GELU is not homogeneous. The paper's scale-symmetry guarantee does not
automatically apply to all transformations here, and eta also compromises
exact homogeneity. Initially zero routes are stabilized with eta rather
than frozen, but adaptive perturbations may still underexplore these routes.
The FIT gradient-group observation is a hypothesis, not proof of failure
cause or proof of a generalization gain.

The fixed finite16 macro epochs, lr.0003, weight decay.003, actual seven
same-FIT T2 parent formula, old Iron, preprocessing and target boundaries
are unchanged. All original689 and outer query labels remain out of the
controller and optimizer. Own-inner selects completed checkpoints before
blind outer. No external pretraining/data, network inference or test-label
reconstruction. Local Bayes orders only observed own-fold feedback and a
protected unseen topology. Related replay and exhausted grammar are not
proven policy self-improvement or learned stopping.
''',encoding='utf8')
print(source)
