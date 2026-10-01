"""Compact actual evidence review; never a controller reward or submission selector."""
from datetime import datetime
import numpy as np
from common import ROOT,read,write,sha
records=[read(p) for p in sorted((ROOT/'results').glob('*/RESULT.json'))]
inner=[r for r in records if r['stage']=='inner']
outer=read(ROOT/'OUTER_REVIEW.json')
details=[];curves=[]
for r in inner:
    history=read(ROOT/'results'/r['id']/'CURVES.json')
    chosen=next((row for row in history if row.get('step',row.get('iteration'))==r['steps']),None)
    curves.append(dict(job=r['id'],selected_steps=r['steps'],parameters=r['parameters'],
        first=history[0],selected=chosen,last=history[-1],recorded_points=len(history)))
    prefix={'grownet':'G_gp_base','rfm_crossfit':'C_diagonal_old','decoded_kernel':'K_gaussian'}[r['config']['line']]
    parent=next(v for v in inner if v['fold']==r['fold'] and v['config']['id']==prefix)
    details.append(dict(job=r['id'],fold=r['fold'],score=r['metrics']['score'],
        actual_parent=parent['id'],delta_vs_actual_parent=r['metrics']['score']-parent['metrics']['score'],
        delta_vs_matched_T2=r['delta_vs_T2'],selected_steps=r['steps']))
causes=[
    dict(line='grownet',observation='Stagewise and measured WMAPE-corrective branch chose GP stage0 in all folds; new weak-function stages reduced FIT error without improving selection.',
         next_hypothesis='Replace unrestricted residual functions with explicit per-field/low-order representation and compare an actual raw-field control. No further stage/seed sweep.'),
    dict(line='rfm_crossfit',observation='Measured shared-diagonal and task-specific crossfit geometry did not exceed the stronger actual old diagonal RFM.',
         next_hypothesis='Change covariance architecture to additive and explicit low-order interaction kernels instead of learning a single global distance.'),
    dict(line='decoded_kernel',observation='Original-unit WMAPE supervision did not beat its Gaussian parent; the earlier robust-likelihood mechanism was already negative.',
         next_hypothesis='Change the function prior/covariance rather than continuing free-coefficient loss optimization.'),
]
write(ROOT/'FEEDBACK_REVIEW.json',dict(status='all_24_inner_and_12_distinct_blind_read',
    local_only=True,rows=details,outer_aggregates=outer['aggregates'],causal_hypotheses=causes,
    controls=dict(gaussian_byte_exact=outer['gaussian_historical_controls_byte_exact'],
                  stronger_diagonal_RFM_byte_exact=outer['diagonal_RFM_historical_controls_byte_exact']),
    no_new_submission_candidate=True,development_folds_reused=True,
    policy_replay='Only observed arms and related views; no strategy improvement is proven.',
    unmeasured_branches=['G_gp_corrective latent_mse','C_crossfit_full shared'],
    held_isolation_boundary='Each subteacher excludes held labels; lawful full-FIT output-coordinate summaries may include held labels.'))
write(ROOT/'REPRESENTATIVE_CURVES_REVIEW.json',dict(curves=curves,
    all_actual_inner_curves_read=True,diagnostic_not_candidate_selection=True))
write(ROOT/'reviewed_jobs.json',dict(reviewed=[dict(id=r['id'],sha256=sha(ROOT/'results'/r['id']/'RESULT.json')) for r in records],
    reviewed_at=datetime.now().astimezone().isoformat(),review='FEEDBACK_REVIEW.json'))
print('actual measurements',len(records),'inner',len(inner),'blind',len(records)-len(inner))
for row in details:
    if row['job'].startswith(('inner_G_gp_stagewise','inner_G_gp_corrective','inner_C_crossfit','inner_K_wmape')):
        print(row)
for line in ['grownet','rfm_crossfit','decoded_kernel']:
    subset=[row for row in curves if next(r['config']['line'] for r in inner if r['id']==row['job'])==line]
    example=next((row for row in subset if 'corrective' in row['job'] or 'taskwise' in row['job'] or 'K_wmape' in row['job']),subset[0])
    print('representative',line,example)
