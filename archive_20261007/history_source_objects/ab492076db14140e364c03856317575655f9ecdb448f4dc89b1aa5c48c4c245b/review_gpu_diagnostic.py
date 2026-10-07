from pathlib import Path
import json,hashlib,datetime,math
ROOT=Path(__file__).resolve().parent.parent
OUT=Path(__file__).resolve().parent
DIAG=ROOT/'training_diagnostics_v1'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
g=read(DIAG/'gradients_COMPLETED.json');d=read(DIAG/'deleted_COMPLETED.json')
local=read(ROOT/'gpu_concept_probe/LOCAL_SCORE.json')
manifest=read(DIAG/'DELETED_MANIFEST.json');own=read(OUT/'RESULT.json')
assert g['pass'] and d['pass'] and g['optimizer_updates']==d['optimizer_updates']==0
assert g['diagnostic_source_sha256']==d['diagnostic_source_sha256']==sha(DIAG/'gpu_diagnostics.py')
assert g['original_contract_sha256']==d['original_contract_sha256']==sha(ROOT/'gpu_concept_probe/CONTRACT.json')
assert sha(DIAG/'deleted_fit.pt')==manifest['sha256']
assert manifest['source_report_sha256']==sha(OUT/'RESULT.json')
assert manifest['source_packet_sha256']==own['private_packet']['sha256']
assert manifest['contains_targets'] is False and manifest['original_concepts_max_diff']==0
assert {(r['arm'],r['step']) for r in g['rows']}=={(a,s) for a in 'PCJ' for s in [0,500]}
assert {(r['arm'],r['step']) for r in d['rows']}=={(a,s) for a in 'PCJ' for s in [0,500]}
gradient_checks=[]
for r in g['rows']:
    assert r['all_state_unchanged']
    assert abs(r['FIT_losses']['normalized_MAE']-sum(r['original_FIT_wmape'])/2)<1e-12
    for key in ['matching_gradient','zero_gradient']:
        v=r[key];assert math.isfinite(v['norm'])
        assert abs(v['ratio_to_MAE']-v['norm']/r['MAE_parameter_gradient_norm'])<1e-15
        assert v['cosine_with_MAE'] is None or -1-1e-12<=v['cosine_with_MAE']<=1+1e-12
    gradient_checks.append(dict(arm=r['arm'],step=r['step'],MAE_equals_meanWMAPE=True,ratios_correct=True))
excess=[]
for a in 'PCJ':
    r0=next(r for r in d['rows'] if r['arm']==a and r['step']==0)
    r5=next(r for r in d['rows'] if r['arm']==a and r['step']==500)
    q0=next(r for r in local['rows'] if r['arm']==a and r['step']==0)
    q5=next(r for r in local['rows'] if r['arm']==a and r['step']==500)
    b=[x-y for x,y in zip(r0['deleted_concepts_fixed_intercepts_FIT_wmape'],r0['original_FIT_wmape'])]
    s=[x-y for x,y in zip(r5['deleted_concepts_fixed_intercepts_FIT_wmape'],r5['original_FIT_wmape'])]
    excess.append(dict(arm=a,step0_deletion_effect_WMAPE=b,step500_deletion_effect_WMAPE=s,
        excess_over_step0_WMAPE=[x-y for x,y in zip(s,b)],
        existing_inner_500_minus_0_WMAPE=[q5['inner'][k]-q0['inner'][k] for k in ['wmape_iron','wmape_time']],
        note='Scale/direction comparison only. FIT perturbation excess is not a causal decomposition of heldout error.'))
review={
 'status':'INDEPENDENT_STATIC_AND_AGGREGATE_REVIEW_PASS_WITH_CAUSAL_LIMITS',
 'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
 'reviewer':'steel2_evidence_audit',
 'new_training':False,'decode_reexecuted':False,'query_truth_read':False,
 'sources':[{'path':str(p),'sha256':sha(p)} for p in [DIAG/'gpu_diagnostics.py',DIAG/'prepare_deleted.py',DIAG/'DELETED_MANIFEST.json',DIAG/'gradients_COMPLETED.json',DIAG/'deleted_COMPLETED.json',ROOT/'gpu_concept_probe/source/concept_engine.py',ROOT/'gpu_concept_probe/source/concept_model.py',ROOT/'gpu_concept_probe/source/state_tools.py']],
 'numerical_scope_review':[
  'Each chunk loss is a per-row mean with fixed2target/27concept factors. Multiplication by chunk_rows/1468 correctly reconstructs fullFIT loss and raw parameter-gradient mean; final short chunk is weighted correctly.',
  'Model uses rowwise LayerNorm, no cross-row normalization/dropout; autograd g.sum derivative obtains individualrow concept derivative. FullFIT chunk summation is valid up to floating-point order, not a proof of bitwise equivalence to monolithic evaluation.',
  'Parameter order is identical for MAE/match/zero vectors; unusedgradients become0; gradient vectors accumulate before norms and cosines. Reported ratio is norm(mean raw penalty gradient)/norm(mean raw MAE gradient), not mean perrow ratio.',
  'FullFIT normalized physicalMAE equals arithmetic mean of two WMAPEs since units are fullFIT target means; all6 reported values crosscheck within1e-12.',
  'Raw aggregate gradient ratio cannot identify actual minibatch contribution, historical gradient clipping, Adam exp_avg/exp_avg_sq preconditioning, coordinatewise update magnitude, or the causal reason for worse inner risk.',
 ],
 'restore_and_intervention_review':[
  'Root code checks originalsource/FIT/checkpoint hashes then uses ConceptEngine.restore, which checks immutable FIT/source/runtime, fullstate digest, optimizer parameter objects/step/moments, and all RNG. Same saved original FIT WMAPE reproduces beforediagnosis.',
  'torch.autograd.grad returns gradients without optimizer.step or backward gradient accumulation. Complete computational state digest is checked before/after and includes model, optimizer, RNG, rowgenerator, step, counters. All6 endpoints report unchanged.',
  'Deleted packet provenance links to independently checked conditionaldelete NPZ; IDs/category/originalconcepts checked during extraction; exported GPU payload contains only ids+deletedconcepts, no added labels/intercepts.',
  'e.predict applies saved original normalization and original intercepts. Only27concept values are replaced. This is a valid diagnostic intervention, not exactnative fullconditionaldelete, trainingmethod, deployablecrossfit model, or out-of-sample improvement.',
  'This reviewer checked code/hash/aggregates; did not independently rerun GPU restore/decode. Runtime equalities are supplied completed receipts with matching source hash.',
 ],
 'gradient_arithmetic_checks':gradient_checks,
 'actual_gradient_interpretation':{'C_at500_matching_raw_gradient_ratio':0.0007391890120399055,'C_percent':0.07391890120399055,'J_at500_zero_raw_gradient_ratio':0.01692602492198967,'J_percent':1.692602492198967,
    'admissible_claim':'At the saved500 endpoints, these fullFIT raw penalty gradients are small relative to fullFIT raw MAE gradients.',
    'inadmissible_claim':'The penalty had only these percentages of each historical Adam update, was inactive, or larger lambda would solve the failure.'},
 'self_influence_excess':excess,
 'self_influence_interpretation':{
  'supported':'Nativegeometry has substantial FIT self-influence. Learnedmodel prediction sensitivity increases, especially Iron, but error-effect excess must be measured relative to sameintervention native0.',
  'Time_conclusion':'Time excess P=+0.000176002, C=-0.000024765, J=-0.000314868 WMAPE versus native0; all three have worsened innerTime by roughly+.00504/+.00642/+.00720. This intervention does not support increased own-label concept dependence as a sufficient/universal explanation of the Time regression.',
  'Iron_conclusion':'Iron excess is positive around+.000843 to+.001338 WMAPE, supporting some increased sensitivity but not a unique or complete explanation of innerIron regression.',
  'limits':'Other nonlinear variance/context freedom, compression, mismatch and trainingpath remain possible. Lack of Time excess does not prove absence of leakage-like optimism elsewhere; no freshlabels, alteredtraining or newcandidate is authorized by this diagnosis.'},
 'no_result_rewrite':str(OUT/'RESULT.json'),
}
(OUT/'REVIEW_GPU_DIAGNOSTIC.json').write_text(json.dumps(review,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'status':review['status'],'review_path':str(OUT/'REVIEW_GPU_DIAGNOSTIC.json'),'excess':excess},ensure_ascii=False))
