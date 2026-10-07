"""Aggregate FIT-only diagnostic and a different supervised objective hypothesis."""
from common import ROOT,read,write,sha
import numpy as np
p=ROOT/'weight_distribution_origin_v39'
groups=[]
for fold,plan in read(p/'DATA_MANIFEST.json')['plans'].items():
    d=dict(np.load(plan['warm_inner'],allow_pickle=False))
    raw=d['fit_x'];y=d['fit_y'];unit=y[:,1].mean()
    rows=[dict(spout=float(g),FIT_rows=int(np.sum(raw[:,21]==g)),
        base_absolute_time_loss_global_unit=float(np.mean(abs(y[raw[:,21]==g,1]-raw[raw[:,21]==g,23]))/unit))
        for g in np.unique(raw[:,21])]
    groups.append(dict(fold=fold,data_sha256=sha(plan['warm_inner']),groups=rows,
        labels_read_only_FIT=True,no_selection_or_outer_truth_read=True))
write(ROOT/'FIT_SPOUT_RISK_DIAGNOSTIC.json',dict(scope='actual own-FIT base only',
    rows=groups,rare_group_or_domain_shift_cause_proven=False,
    interpretation='Two approximately balanced real spout groups; group2 base FIT absolute loss is modestly higher in all three inner FITs. This is not a proof of test group shift or improvement.'))
proposal=dict(status='primary_source_and_FIT_only_diagnostic_complete_pending_full_model_tests_freeze_training',
    parent_review='weight_distribution_origin_v39/ROOT_CURVE_INTERPRETATION.json',
    mechanism='Change label-risk aggregation from population mean to equal-real-spout and adaptive worst-spout risk at lawful same-FIT neural starts',
    primary_sources=[
        dict(url='https://arxiv.org/pdf/1911.08731',sections='2 eq3-4; 5 eq7 and Algorithm1; regularization limitations3.1-3.2'),
        dict(url='https://github.com/kohpangwei/group_DRO/blob/master/loss.py',functions='compute_group_avg and compute_robust_loss, detached exponentiated group weights')],
    observations=['V39 function integration is active and source-exact but has no new strong-parent gain; ordinary selected trajectories also do not transfer reliably.',
        'FIT real spout groups1/2 are approximately balanced, not a demonstrated rare-group problem. Group2 base absolute Time risk is consistently modestly higher.',
        'Group-aware risk may change the learned function where post-training averaging does not; this is an unproven hypothesis and can hurt average competition loss.'],
    homology=dict(scope='narrow four task research trees',explicit_group_DRO_implementation_found=False,
        previous_worst_teacher_scale_and_standard_spout_feature_existing=True,
        proposed_difference='adaptive adversary across actual official spout identities, not teacher sizes, feature_attention, SAM parameter neighborhoods or posterior bank averaging',
        not_full_history_novelty_claim=True,required_next='recheck actual source/runtime before implementation'),
    proposed_pairing=['actual V12 ordinary continue/expand/hidden topology controls with full trajectories exact',
        'same-FIT same-init same exposure fixed equal-group risk control',
        'same-FIT same-init same exposure detached exponentiated group risk update, eta_q1.0 fixed, no group adjustment tuning',
        'original formula/oldIron/strong actual T2 and forest controls'],
    math={'per_row':'absolute Time error / global FIT mean Time',
        'group_loss':'mean normalized loss among present FIT rows of each actual spout',
        'adversary':'q <- normalize(q * exp(eta_q * detached group loss)); q initially uniform',
        'parameter_loss':'sum present-group normalized q_g * group_loss_g; no backprop through adversary update',
        'missing_group':'retain adversary state; explicit present-only normalization for a minibatch, declared adaptation',
        'fixed_equal_group_control':'same present-group normalization, fixed uniform q',
        'adaptation':'finite existing minibatches/AdamW and official spout grouping rather than paper task label-attribute groups; no convergence guarantee'},
    tests_required=['simplex conservation and exponential ratios against direct formula',
        'equal losses keep uniform, detached group update gives intended parameter gradient',
        'absent groups cannot fabricate losses or NaNs; single-group identity',
        'ordinary actual source/FIT complete trajectory/prediction/epoch identity',
        'FIT-only true-spout assignment; no IDs as time or query group statistics',
        'frozen capsules/reference/statistics and Product-round10/oldIron/save-load invariant'],
    fixed_budget='16 epochs as actual ordinary control; own-inner completed0/2/4/8/12/16 only',
    outer_protocol='graph/risk/epoch frozen own-inner before blind refit; no outer selection, reward or mixing; original689 closed',
    no_failure_parameter_sweep=True,no_external_data_or_weights=True,
    full_model_implemented=False,trained=False,scientific_promotion=False,new_submission_created=False)
write(ROOT/'GROUP_RISK_ORIGIN_PROPOSAL.json',proposal)
print(dict(proposal_only=True,FIT_group_diagnostics=groups,no_model_running_claim=True))
