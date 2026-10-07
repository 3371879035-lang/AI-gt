"""Close reviewed density evidence; register a distinct Fisher/tree proposal."""
from datetime import datetime,timezone,timedelta
from common import ROOT,read,write,sha,alive
phase=ROOT/'distribution_origin_v16';review=read(phase/'FEEDBACK_REVIEW.json')
if alive(read(phase/'DRIVER.json')['identity']):raise RuntimeError('Do not close live phase')
if not review['all_checks_passed'] or review['completed_unique_jobs']!=44 or len(read(phase/'reviewed_jobs.json')['reviewed'])!=44:raise ValueError('All 44 independent reviews required')
findings=[
    'All 44 artifacts/source/data/model/prediction hashes, saved inference and original-unit metrics independently verified; selected saved NLL and median-CDF also checked.',
    'Six actual historical forest controls and actual T2 outer are exact; pre-metric gate precedes outer truth.',
    'Conditional spline Time selected stages 16/0/8. Against strongest same-fold parents outer deltas are -0.02362728/-0.00258503/-0.01335991.',
    'Shared spline Time is slightly better than Gaussian in dev0/dev2 but still loses -0.01051820/-0.00258503/-0.02177961 to the strongest parents.',
    'Conditional direct spline loses 1.37127/1.43628/1.50272 to the strong parents and also loses 0.28331/0.27222/0.30421 to paired direct Gaussian. Do not explain all failure by residual overfitting.',
    'Real conditional shape motion at stage64 is 0.30017/0.32522/0.29389 for Time; FIT NLL decreases while own-inner selection NLL and point score deteriorate. No scale floor saturation was observed.',
    'Selected line winners against strong parents average -0.01940127867; dev1 winner inherits the historical forest and is not a newly learned improvement.',
    'Static/learned replay each probe 8 observed arms and have identical terminal best in all folds; no demonstrated policy gain.',
]
review['causal_findings']=findings;write(phase/'FEEDBACK_REVIEW.json',review)
registry=read(ROOT/'PHASES_REVIEWED.json')
entry=dict(phase=str(phase),unique_RESULT_count=44,failed=0,feedback_review_sha256=sha(phase/'FEEDBACK_REVIEW.json'),reviewed_jobs_sha256=sha(phase/'reviewed_jobs.json'))
registry['phases']=[p for p in registry['phases'] if p['phase']!=str(phase)]+[entry]
total=sum(p['unique_RESULT_count'] for p in registry['phases'])
if total!=655:raise ValueError('Unexpected unique-job total')
registry.update(total_actual_unique_jobs=total,total_actual_unique_jobs_reviewed=total);write(ROOT/'PHASES_REVIEWED.json',registry)
old=read(ROOT/'CONDITIONAL_DISTRIBUTION_ORIGIN_PROPOSAL.json')
old.update(status='complete_independently_reviewed_not_promoted',completed_counts=dict(inner=24,unique_blind_outer=20,failed=0),feedback_review=str(phase/'FEEDBACK_REVIEW.json'),feedback_review_sha256=sha(phase/'FEEDBACK_REVIEW.json'),driver_normal_ended=True,scientific_promotion=False)
write(ROOT/'CONDITIONAL_DISTRIBUTION_ORIGIN_PROPOSAL.json',old)
now=datetime.now(timezone(timedelta(hours=8))).isoformat()
proposal=dict(status='causal_proposal_not_implemented',implemented=False,engineering_checked=False,independently_frozen=False,training_started=False,
    created=now,mechanism='Analytic Fisher natural-gradient conditional location/log-scale boosting with FIT-only trees',
    actual_source=str(phase/'FEEDBACK_REVIEW.json'),actual_source_sha256=sha(phase/'FEEDBACK_REVIEW.json'),actual_curve_review=str(phase/'REPRESENTATIVE_CURVES_REVIEW.json'),
    evidence=findings,change='Change conditional function representation from MLP to additive parameter trees and update geometry from ordinary likelihood gradients to analytic Fisher-preconditioned fields; pair ordinary/natural Gaussian and robust Laplace.',
    primary_sources=[dict(title='NGBoost',url='https://proceedings.mlr.press/v119/duan20a.html',sections=['3.2','3.4','Algorithm1']),dict(url='https://github.com/stanfordmlgroup/ngboost/blob/master/ngboost/distns/normal.py'),dict(url='https://github.com/stanfordmlgroup/ngboost/blob/master/ngboost/distns/laplace.py')],
    hypotheses_not_proven=['Coordinate gradients may overemphasize location when conditional scale shrinks; Fisher geometry changes actual updates.', 'Tree condition functions may improve tabular location estimates, but cannot be assumed to beat T2/forest.', 'Laplace robust likelihood may align point median better; likelihood improvement still does not guarantee WMAPE improvement.'],
    finite_branches=['Matched T2/honest forest controls','Gaussian Time natural gradient','Gaussian Time ordinary gradient paired control','Laplace Time natural gradient','Raw22 independent Gaussian dual natural gradient','Raw22 independent Laplace dual natural gradient'],
    protocol='Each fold uses audited own-FIT OOF parent, fixed own-inner completed stages, source-bound blind outer; official/test/outer labels never reward. Original689 sealed.',
    necessary_engineering_checks=['Score gradients versus finite difference','Fisher versus expected score covariance','Analytic natural field and positive Fisher','Actual FIT line-search decrease and rejected unsafe steps','Exact paired initial density','Actual location/scale updates','FIT-only preprocessing and query label isolation','Direct NaN parent blindness, Time oldIron exact, pickle inference'],
    historical_homology=dict(scope='Narrow actual D:/AI+钢铁 research source search, not all historical experiments',
        ngboost_or_natural_distribution_matches_found=False,global_novelty_claim=False,
        rejected_duplicate=dict(mechanism='ordinary noncrossing/auxiliary pinball multi-quantile head',actual_source='research/t2_full_reproduction_20260930/source/product/distribution.py',source_sha256=sha(ROOT.parents[1]/'research/t2_full_reproduction_20260930/source/product/distribution.py'),reason='Already present in earlier source; do not re-open or call new.'),
        distinction_from_previous='Gaussian kernel marginal likelihood, NODE point MAE and honest conditional-median forest do not learn paired location/log-scale weak learners fitted to the analytic natural gradient.'),
    no_parameter_seed_tree_depth_grid=True,external_weights_or_data=False,official_score_used=False,noise_floor_calibrated=False,
    scientific_promotion=False,new_submission_created=False,source_tests_freeze_and_training_not_yet_done=True)
write(ROOT/'NATURAL_DISTRIBUTION_ORIGIN_PROPOSAL.json',proposal)
current=read(ROOT/'CURRENT_PHASE.json')
current.update(status='complete_independently_reviewed_not_promoted',updated=now,completed_inner=24,completed_outer=20,failures=0,
    actual_counts_at_handoff=dict(inner=24,unique_blind_outer=20,failed=0),total_actual_unique_jobs_reviewed=total,driver_normal_ended=True,
    completed_review=str(phase/'FEEDBACK_REVIEW.json'),next_origin_real_training_started=False,
    next_independent_origin_proposal=str(ROOT/'NATURAL_DISTRIBUTION_ORIGIN_PROPOSAL.json'),next_cause_proposal=str(ROOT/'NATURAL_DISTRIBUTION_ORIGIN_PROPOSAL.json'),scientific_promotion=False,new_submission_created=False)
write(ROOT/'CURRENT_PHASE.json',current)
print(dict(actual_reviewed_unique_jobs=total,complete_density_not_promoted=True,new_natural_proposal_only=True))
