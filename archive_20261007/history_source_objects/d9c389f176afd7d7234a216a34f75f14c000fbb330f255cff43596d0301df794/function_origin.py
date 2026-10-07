"""Scientific loss boundary: OOF anchor versus complete current-FIT function.

No teacher loading, fit orchestration, query truth or official IO. The optimizer
and mutable expert graph are the unchanged source-bound E235 primitives. This
file defines the sole paired intervention, not a ready-to-run actual learner.
"""
import hashlib,json,math
ARMS=('oof_training_anchor','fullfit_function_anchor')
def full_function_roles(recipe):
    members=recipe['members'];base=recipe['roles']['base6'];top=recipe['roles']['top16']
    if len(members)!=19 or [m['index'] for m in members]!=list(range(19)) or len(base)!=7 or len(top)!=16:raise ValueError('Exact19/base7/top16 recipe')
    if len(set(base))!=7 or len(set(top))!=16 or not set(base+top)<=set(range(19)):raise ValueError('Unique valid role IDs')
    coeff=[.15/len(base)*(i in base)+.5/len(top)*(i in top) for i in range(19)]
    mutable=[i for i,m in enumerate(members) if 'rebuilt_job' in m]
    if mutable!=list(range(6,19)):raise ValueError('Original13 pool roles')
    return dict(frozen_actual_baseline_coefficient=.35,
        frozen_original_six=[dict(index=i,seed=members[i]['seed'],coefficient=coeff[i]) for i in range(6)],
        trainable_pool13=[dict(index=i,member=members[i]['rebuilt_job'],coefficient=coeff[i]) for i in mutable],
        mutable_coefficient_mass=sum(coeff[i] for i in mutable),
        calibration='Subtract frozen current-stage W07 calibration shift after full raw aggregation; do not recalibrate trained updates',
        coupling='E235 addition only: FITmean*G_theta(v_theta/FITmean), zero final head at epoch0; not a pretrained W07 member',
        Iron='Frozen original canonical V20Y Iron; no Iron training/supervision')
def row_hash(ids):
    if not ids or any(type(x)is not int or x<0 for x in ids) or len(set(ids))!=len(ids):raise ValueError('Unique FIT/query IDs')
    return hashlib.sha256(json.dumps(sorted(ids),separators=(',',':')).encode()).hexdigest()
def boundary(proof):
    fit=set(proof['fit_ids']);query=set(proof['query_ids']);row_hash(proof['fit_ids']);row_hash(proof['query_ids'])
    if fit&query or set(proof['worker_target_ids'])!=fit:raise ValueError('Stage FIT-only worker labels')
    if set(proof['normalizer_fit_ids'])!=fit:raise ValueError('Same original stage FIT normalizers')
    if set(proof['fullfit_parent_fit_ids'])!=fit:raise ValueError('Full stage parent, never full2754 deployment model')
    if proof['unique_w07_members']!=19 or proof['mutable_pool_members']!=13:raise ValueError('Complete19 baseline;13 mutable is not full19')
    if proof['pool_coefficient_mass']!=0.42767857142857143:raise ValueError('Original full function coefficients, no normalized13 substitute')
    if not proof['full_function_query_replay_exact'] or not proof['original_round10_preserved']:raise ValueError('Replay original full19 graph before any training')
    if proof['query_truth_fields_present'] or proof['query_labels_used']:raise ValueError('Independent scorer only')
    for source in ('fullfit_parent','oof_parent','mutable_pool','calibration'):
        ancestors=set(proof[source+'_label_ancestors'])
        if not ancestors<=fit or ancestors&query:raise ValueError(source+' ancestry escaped current FIT')
    return dict(status='DECLARED_CURRENT_STAGE_FUNCTION_BOUNDARY_PASS',fit_hash=row_hash(proof['fit_ids']),query_hash=row_hash(proof['query_ids']),
        fit_full_parent_own_label_path=True,fit_self_risk_is_honest_oof=False,pure_teacher_size_effect=False,
        scope='Declared metadata only; exact bundle/capsule/source execution receipts still required')
def origin(arm,oof_fit_time,fullfit_function_time):
    if arm not in ARMS:raise ValueError('Frozen anchor-only arms')
    if len(oof_fit_time)!=len(fullfit_function_time):raise ValueError('Same ordered FIT rows')
    for values in (oof_fit_time,fullfit_function_time):
        if not values or any(not math.isfinite(x) or x<=0 for x in values):raise ValueError('Finite positive native-minute origins')
    return list(oof_fit_time if arm==ARMS[0] else fullfit_function_time)
def tensor_prediction(network,inputs,frozen_values,base,fit_mean_time):
    # E235 JointNetwork.delta computes the original coefficient-weighted
    # physical13 delta plus unrestricted scale*coupling. No reduced13 average.
    return base+network.delta(inputs,frozen_values,fit_mean_time)
def tensor_loss(network,inputs,frozen_values,base,fit_truth,fit_mean_time):
    return (tensor_prediction(network,inputs,frozen_values,base,fit_mean_time)-fit_truth).abs().mean()/fit_mean_time
def scalar_probe(base,mutable_values,frozen_values,coefficients,coupling,fit_mean):
    if not(len(mutable_values)==len(frozen_values)==len(coefficients)):raise ValueError('Same experts')
    return base+sum(c*(v-a) for c,v,a in zip(coefficients,mutable_values,frozen_values))+fit_mean*coupling
def native_l1_derivative(prediction,truth,derivative,fit_mean):
    if fit_mean<=0:raise ValueError('Positive FIT-only scale')
    return (1 if prediction>truth else -1 if prediction<truth else 0)*derivative/fit_mean
