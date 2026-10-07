"""Exact frozen Time-L1 gain geometry. No fitting, scaling search or data IO."""
import math,sys

def decompose(truth,parent,prediction,groups=None):
    y,p,q=[list(map(float,v)) for v in (truth,parent,prediction)]
    if not y or len(y)!=len(p) or len(y)!=len(q):raise ValueError('Matched nonempty frozen rows')
    if any(not math.isfinite(v) or v<=0 for seq in (y,p,q) for v in seq):raise ValueError('Finite positive physical Time values')
    if groups is None:groups=['all']*len(y)
    else:
        groups=list(groups)
        if len(groups)!=len(y):raise ValueError('Group/row identity')
        if any(not isinstance(v,(str,int,float)) or isinstance(v,float) and not math.isfinite(v) for v in groups):raise ValueError('Finite published group identifiers')
    rows=[]
    for target,origin,served,g in zip(y,p,q,groups):
        r=target-origin;d=served-origin
        signed=d if r>=0 else -d
        overshoot=2*max(signed-abs(r),0.)
        gain=abs(r)-abs(r-d)
        # At exact zero residual, directional improvement is -abs(d), not d.
        directional=d if r>0 else -d if r<0 else -abs(d)
        tol=64*sys.float_info.epsilon*max(1.,abs(r),abs(d))
        if abs(gain-(signed-overshoot))>tol:raise ArithmeticError('Exact L1 identity numerical mismatch')
        rows.append((g,abs(r),abs(r-d),d,signed,overshoot,gain,directional))
    def aggregate(values):
        n=len(values);mean=lambda i:math.fsum(row[i] for row in values)/n
        directional=mean(7)
        return {'rows':n,'parent_MAE_min':mean(1),'frozen_student_MAE_min':mean(2),'mean_abs_correction_min':math.fsum(abs(row[3]) for row in values)/n,'signed_alignment_min':mean(4),'crossing_overshoot_min':mean(5),'actual_MAE_gain_min':mean(6),'right_directional_improvement_at_parent_min':directional,'favorable_row_fraction':sum(row[6]>0 for row in values)/n,'harmful_row_fraction':sum(row[6]<0 for row in values)/n,'gain_on_favorable_rows_per_allrows_min':math.fsum(max(row[6],0.) for row in values)/n,'loss_on_harmful_rows_per_allrows_min':math.fsum(max(-row[6],0.) for row in values)/n,'classification':'frozen_direction_non_descent_no_positive_uniform_shrink_can_help_on_these_rows' if directional<=0 else 'descent_direction_endpoint_harm_consistent_with_overshoot' if mean(6)<0 else 'descent_direction_endpoint_improvement','classification_scope':'Exact observed frozen-vector L1 geometry only; no alpha optimized, no population significance or causal teacherworld attribution'}
    overall=aggregate(rows);groups_out={str(g):aggregate([row for row in rows if row[0]==g]) for g in dict.fromkeys(groups)}
    return {'overall':overall,'by_declared_fit_spout':groups_out,'new_predictions_created':False,'fits':0,'alpha_fitted_or_scanned':False,'labels_scope':'Caller must authorize train-only targets; never official/test/outer targets','individual_rows_emitted':False}
