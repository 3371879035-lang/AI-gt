"""A different inference/state-estimation mechanism, not a robust-head sweep."""
from datetime import datetime
from common import ROOT,read,write,sha
p=ROOT/'robust_origin_v38'
assert (p/'REPORT.json').exists() and read(p/'PRE_METRIC_GATE.json')['passed']
proposal=dict(status='eight_numerical_primitives_passed_pending_full_model_and_audit_closure',
 created=datetime.now().astimezone().isoformat(),
 valid_feedback_source=str(p/'OUTER_REVIEW.json'),source_hash=sha(p/'OUTER_REVIEW.json'),
 completed_inner_rows=51,completed_blind_unique_rows=47,
 prior_audit_status='in progress; do not count 98 as independently root-reviewed yet',
 cause_evidence=[
  'All 24 new Time/dual models selected zero. Converged robust estimation and nonzero IFT feature gradients did not improve their own-inner parent.',
  'At120, implicit Time FIT97.396/97.446/97.487 while inner95.576/95.548/95.502. Satisfying the estimating equation did not resolve the representation/risk gap.',
  'Independent robust direct learns beyond stopped reconstruction-only control but remains below actual strong parent. Frozen direct changes against matched L2 are +.010382/- .224121/+.207173, mixed.',
  'The phase winner strong mean -.0039072630031 is entirely inherited forest/older episodic, not V38 gain. No delta/lambda/seed/epoch sweep or new ZIP.'],
 new_mechanism='Estimate a distribution of aligned full neural parameters along a lawful FIT trajectory; integrate the restored seven-expert function rather than a single endpoint or a new conditional head.',
 motivation_is_hypothesis_not_proven_cause=True,
 primary_sources=[
  dict(url='https://arxiv.org/pdf/1803.05407',sections='3.2 / Algorithm1',
       borrowed='running arithmetic parameter mean along a constant-learning-rate trajectory'),
  dict(url='https://arxiv.org/pdf/1902.02476',sections='3.3-3.4 / Algorithm1',
       borrowed='online mean and second moment; low-rank online deviations plus diagonal Gaussian; integrated predictions'),
  dict(url='https://github.com/wjmaddox/swa_gaussian/blob/master/swag/posteriors/swag.py',
       implementation='collect_model and sample_fullrank',
       borrowed='deviation is against updated running mean; scaling covariance by one half')],
 homology=dict(scope='four task research directories only, source/proposal/review boundary search',
  searched=['bold_search_20261002','evening_dream_20261001','afternoon_dream_20261001','overnight_20260930'],
  searched_tokens=['SWA','SWAG','Polyak','stochastic weight averaging','weight averaging'],
  matching_implementation_found=False,global_historical_first_claimed=False,
  distinctions='T2 seed ensemble and V20 tree posterior averaging exist. Neither is an online low-rank neural parameter covariance on a matched own-FIT warm trajectory.'),
 concrete_next_plan=[
  'Use actual same-FIT seven-expert V12 capsules and their original/expanded/hidden topology; exact old ordinary continuation is mandatory. No full deployment checkpoints in folds.',
  'At fixed cadence collect all trainable parameters from the exact ordinary16-epoch constant-AdamW trajectory, including initial state. Keep frozen reference, normalization, log_center and oldIron outside moments.',
  'Same actual trajectory and exposure: ordinary endpoint, arithmetic parameter mean, actual function-bank mean and a fixed8 antithetic-draw Gaussian function integral. Collect online deviations against current mean, retain max8, covariance .5*(population diagonal+DD.T/(K-1)); rank1 contribution is zero.',
  'AdamW rather than paper SGD and short continuation are explicit adaptations; no posterior correctness, convergence, diversity, noise-floor or flatness guarantee. Parameter average can be a simple earlier effective checkpoint: compare actual own-inner-selected ordinary controls and record bank displacement.',
  'Query inference integrates complete restored seven-network Product/MDV2 formula, including round10 Product. Never average just one subhead then claim exact T2 reconstruction; Time oldIron must remain byte exact.',
  'Borrow architecture/math only; no downloaded weights or datasets. Warm FIT parents are in-sample own-FIT as V12, not OOF. All real query IDs excluded from every teacher/checkpoint training; query targets physically absent.',
  'Before freeze require numerical moment/PSD/zero-variance/antithetic/replay checks plus full actual weight-schema/reference invariance, saved model/group inference, complete ordinary historical trajectory/parameter/prediction reproduction, and label-blind data source binding.',
  'Choose only own-inner completed steps0/2/4/8/12/16 with graph fixed; then independently freeze and blind outer refit. Never use outer to choose bank window, covariance scale, sample seed/count, mixing or promotion.'],
 finite_covariance_scale=.5,max_rank=8,antithetic_draws=8,
 primitive_source=str(ROOT/'weight_distribution_primitives_v39.py'),
 primitive_sha256=sha(ROOT/'weight_distribution_primitives_v39.py'),
 numerical_checks=8,primitive_official_FIT_loaded=False,
 full_model_implemented=False,actual_model_gate_passed=False,independently_frozen=False,
 training_started=False,new_submission_created=False,scientific_promotion=False,
 related_development_folds_reused=True,original689_used=False,official_scores_used=False)
write(ROOT/'WEIGHT_DISTRIBUTION_ORIGIN_PROPOSAL.json',proposal)
publisher=ROOT/'publish.py';text=publisher.read_text(encoding='utf-8')
if "'WEIGHT_DISTRIBUTION_ORIGIN_PROPOSAL.json'" not in text:
 text=text.replace('AGG={',"AGG={'WEIGHT_DISTRIBUTION_ORIGIN_PROPOSAL.json',",1)
publisher.write_text(text,encoding='utf-8')
print(dict(proposal=proposal['status'],numerical_checks=8,full_model=False,training=False))
