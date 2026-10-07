from datetime import datetime
from common import ROOT,read,write,sha
records=[read(p) for p in sorted((ROOT/'results').glob('*/RESULT.json'))]
inner=[r for r in records if r['stage']=='inner']
outer=read(ROOT/'OUTER_REVIEW.json')
parents={'field_graph':'S_additive_control','anova_kernel':'A_gaussian','tangent_function':'TF_actual_GP'}
rows=[];curves=[]
for r in inner:
    parent=next(v for v in inner if v['fold']==r['fold'] and v['config']['id']==parents[r['config']['line']])
    rows.append(dict(job=r['id'],fold=r['fold'],score=r['metrics']['score'],steps=r['steps'],
        actual_parent=parent['id'],delta_vs_actual_parent=r['metrics']['score']-parent['metrics']['score'],
        delta_vs_matched_T2=r['delta_vs_T2']))
    h=read(ROOT/'results'/r['id']/'CURVES.json')
    curves.append(dict(job=r['id'],first=h[0],selected=next((v for v in h if v.get('step')==r['steps']),None),
        last=h[-1],points=len(h),parameters=r['parameters']))
write(ROOT/'REPRESENTATIVE_CURVES_REVIEW.json',dict(all_actual_inner_curves_read=True,
    curves=curves,diagnostic_not_submission_selection=True))
write(ROOT/'FEEDBACK_REVIEW.json',dict(status='all_27_inner_and_23_blind_actual_results_read',
    rows=rows,aggregates=outer['aggregates'],controls=dict(
    gaussian_byte_exact=outer['gaussian_historical_controls_byte_exact'],
    fixed100_GP_byte_exact=outer['actual_GP_starting_function_byte_exact']),
    causal_hypotheses=[
        dict(line='field_graph',finding='Sparse pair Attention improves actual additive control by 1.2826690787 outer points, yet stays below matched T2 by 0.6757155338; broadening the raw-field graph is not enough.'),
        dict(line='anova_kernel',finding='All-pairs covariance improves the weak new additive prior but still loses to actual old Gaussian; do not promote weak-control gains.'),
        dict(line='tangent_function',finding='Small positive inner correction does not transfer: average outer versus own actual GP -0.0083254486; FIT-trained dev2 most negative.',
             next='Change residual supervision and starting mean: lawful T2 crossfit-OOF errors instead of GP in-sample errors. Requires verified actual teacher provenance and full deployment path; currently a hypothesis only.')],
    no_new_promotable_submission=True,reused_development_folds=True,
    unknown_arm_scores_not_fabricated=True,policy_effectiveness_not_proven=True,
    original689_accessed=False,official_scores_used=False))
write(ROOT/'reviewed_jobs.json',dict(reviewed=[dict(id=r['id'],sha256=sha(ROOT/'results'/r['id']/'RESULT.json')) for r in records],
    reviewed_at=datetime.now().astimezone().isoformat(),review='FEEDBACK_REVIEW.json'))
for line in parents:
    wanted=[c for c in curves if c['job'].startswith({'field_graph':'inner_S_target','anova_kernel':'inner_A_all','tangent_function':'inner_TF_fit'}[line])]
    for c in wanted:
        for key in ('first','selected','last'):
            v=c[key]
            if v:
                print(c['job'],key,v.get('step'),v.get('training'),v.get('selection'))
print('reviewed actual jobs',len(records))
