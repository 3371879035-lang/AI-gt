"""Inspect FIT geometry only, without reading selection or outer truth."""
import numpy as np
from common import ROOT,read,write,sha
phase=ROOT/'shared_origin_v22';session=read(phase/'SESSION.json');rows=[]
for fold,plan in session['plans'].items():
    if sha(plan['inner'])!=plan['inner_sha256']:raise ValueError('Bound FIT source')
    with np.load(plan['inner'],allow_pickle=False) as z:x=z['fit_x'][:,:22].copy()
    span=np.ptp(x,axis=0);active=span>0
    iqr=np.quantile(x,.75,axis=0)-np.quantile(x,.25,axis=0)
    ratio=iqr[active]/span[active]
    gaps=[]
    for j in np.flatnonzero(active):
        u=np.unique(x[:,j]);p=np.diff(u)/span[j]
        gaps.append(float(p.max()))
    rows.append(dict(fold=fold,data_sha256=plan['inner_sha256'],FIT_rows=len(x),active_fields=int(active.sum()),
        median_IQR_over_range=float(np.median(ratio)),minimum_IQR_over_range=float(ratio.min()),maximum_IQR_over_range=float(ratio.max()),
        fields_IQR_below_point1_range=int((ratio<.1).sum()),fields_IQR_below_point2_range=int((ratio<.2).sum()),
        median_largest_adjacent_gap_over_range=float(np.median(gaps)),maximum_largest_adjacent_gap_over_range=float(max(gaps)),
        only_FIT_features_used=True,query_features_or_truth_read=False,per_field_ID_values_or_vectors_not_copied=True))
write(ROOT/'FIT_SOFT_COORDINATE_DIAGNOSTIC.json',dict(status='aggregate_FIT_geometry_diagnostic_only',rows=rows,
    raw_range_logistic_coordinates=True,not_proof_feature_compression_causes_prediction_error=True,
    no_model_or_policy_modified=True,no_truth_or_official_score_used=True))
print(rows)
