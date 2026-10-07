"""Target-free frozen affine parent-origin transport. No fit, IO or model load."""
import math


def summarize(*, parent, alternate_parent, frozen_raw_time, beta,
              original_fit_or_query_ids, alternate_teacher_fit_ids,
              alternate_calibration_fit_ids, groups=None, floor=1e-6):
    """No target parameter is accepted. Caller must bind frozen coefficients.

    Alternate query exclusion is checked row-by-row. Other queried-row labels
    in an OOF teacher remain permissible ONLY for target-free retrospective
    sensitivity; this function never scores that world.
    """
    vectors=[list(map(float,v)) for v in (parent,alternate_parent,frozen_raw_time,beta)]
    p,a,raw,b=vectors
    ids=list(original_fit_or_query_ids)
    if not ids or len(set(ids))!=len(ids) or any(len(v)!=len(ids) for v in vectors):
        raise ValueError('Exact nonempty unique row alignment')
    if not math.isfinite(floor) or floor<=0 or any(not math.isfinite(x) for v in vectors for x in v):
        raise ValueError('Finite vectors and positive floor')
    if any(x<=0 for v in (p,a) for x in v):raise ValueError('Positive physical parents')
    fit=list(alternate_teacher_fit_ids);cal=list(alternate_calibration_fit_ids)
    if len(fit)!=len(ids) or len(cal)!=len(ids):raise ValueError('Per-row teacher provenance')
    if any(row in set(t) or row in set(c) for row,t,c in zip(ids,fit,cal)):
        raise ValueError('Alternate origin must exclude own query target from fit/calibration')
    g=['all']*len(ids) if groups is None else list(groups)
    if len(g)!=len(ids) or any(not isinstance(x,(str,int,float)) for x in g):
        raise ValueError('Declared X-only groups')
    if any(isinstance(x,float) and not math.isfinite(x) for x in g):raise ValueError('Finite groups')
    if len(set(map(str,g)))!=len(set(g)):raise ValueError('Group display keys must be unambiguous')
    rows=[]
    for x,q,r,k,group in zip(p,a,raw,b,g):
        dp=q-x
        correction_change=k*dp
        transported_raw=r+(1+k)*dp
        if any(not math.isfinite(v) for v in (dp,correction_change,transported_raw)):
            raise ValueError('Finite transported arithmetic')
        orig=max(r,floor);alternate=max(transported_raw,floor)
        # Served correction = clipped output minus its own origin.
        served_correction_change=(alternate-q)-(orig-x)
        clip_change=served_correction_change-correction_change
        rows.append((group,dp,r-x,correction_change,alternate-orig,
                     served_correction_change,clip_change,k,r<=floor,transported_raw<=floor))
    def aggregate(v):
        n=len(v);mean=lambda i:math.fsum(x[i] for x in v)/n
        meanabs=lambda i:math.fsum(abs(x[i]) for x in v)/n
        return dict(rows=n,parent_change_mean_min=mean(1),parent_change_meanabs_min=meanabs(1),
                    original_raw_correction_meanabs_min=meanabs(2),
                    raw_correction_origin_change_mean_min=mean(3),
                    raw_correction_origin_change_meanabs_min=meanabs(3),
                    raw_correction_origin_change_maxabs_min=max(abs(x[3]) for x in v),
                    served_output_change_meanabs_min=meanabs(4),
                    served_correction_origin_change_meanabs_min=meanabs(5),
                    clipping_interaction_meanabs_min=meanabs(6),
                    beta_mean=mean(7),beta_meanabs=meanabs(7),
                    original_clipped_rows=sum(x[8] for x in v),alternate_clipped_rows=sum(x[9] for x in v))
    return dict(overall=aggregate(rows),by_declared_X_group={str(k):aggregate([r for r in rows if r[0]==k]) for k in dict.fromkeys(g)},
                scope='Target-free retrospective frozen-function sensitivity; no alternate-world score or causal training-size attribution',
                targets_accepted=False,targets_decoded=0,new_fits=0,checkpoint_loads_in_source=0,
                alpha_fitted=False,raw_rows_emitted=False,official_reward=False,
                population_extremum_or_noise_floor_established=False)
