"""Root conclusions from fully parsed, source-bound internal pairs; no new fits."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from close_open_frontiers import save, ROOT, read, sha

g=read(HERE/'GROUPSORT_ACTUAL_VALIDATED_COMPACT.json')
assert g['complete_dev0_internal_pair'] and not g['outer_scored']
assert g['total_optimizer_updates']==2048
save('WHOLE_FUNCTION_GROUPSORT_ROOT_ENGINEERING_RESULT_REVIEW.json',
     'MODEL_GROUPSORT_INTERNAL_PAIR','MODEL_DREAM_WHOLE_FUNCTION_GROUPSORT',g['arms'],
     'Both arms actually learned from the same starting graph. Unconstrained fit falls to1.370min while inner worsens to7.579min; its best learned inner6.374min remains worse than matching W074.990min. The whole-function unit spectral constraint is active and verified, but fit and inner stay around15min. Both select parent0. The fit-only disjoint-pair bound0.652min is too weak to explain this constrained training error. This run does not isolate optimization versus an overly restrictive prior/representation, nor prove a noise floor. Stop this fixed recipe, not all sensitivity-aware modeling; do not rescue by radius/lr/width/clock sweeps.',
     dict(compact_sha256=sha(HERE/'GROUPSORT_ACTUAL_VALIDATED_COMPACT.json'),source_gate_sha256=sha(HERE/'WHOLE_FUNCTION_GROUPSORT_SOURCE_ROOT_REVIEW.json')),
     actual_worker_calls=4,actual_optimizer_updates=2048,matched_rows=g['matched'],
     representative_rows=g['representative_rows'],convergence_established=False,
     cold_child_identity_not_persisted_in_original_helper=True)

c=read(HERE/'CHERRY_ACTUAL_VALIDATED_COMPACT.json')
assert c['original_moving_control_curve_and_prediction_exact'] and not c['outer_scored']
assert c['total_worker_fits']==4 and c['total_sweeps']==640
save('POSTERIOR_MIGRATION_ROOT_ENGINEERING_RESULT_REVIEW.json',
     'MODEL_CHERRY_MIGRATION_INTERNAL_PAIR','MODEL_DREAM_BAYESIAN_PARTITION_CHERRY_MIGRATION',c['arms'],
     'The veto control exactly reproduces the preceding moving-tree function and curve. The new reversible cherry move is active with502 accepted selection moves. It improves final fit Iron MAE24.475→23.204t but worsens same-clock inner27.207→28.296t, both worse than matching W0720.112t. Ownrefit fit also improves; cold checks pass. Thus this finite new transition does not produce observed validation gain. No proof that mixing was the root cause or that160 sweeps reached posterior convergence. Stop this fixed transition recipe without seed/depth/clock rescue; let the proposal model use the actual fit/generalization gap and history.',
     dict(compact_sha256=sha(HERE/'CHERRY_ACTUAL_VALIDATED_COMPACT.json'),source_gate_sha256=sha(HERE/'POSTERIOR_MIGRATION_SOURCE_ROOT_REVIEW.json')),
     actual_fits=4,actual_sweeps=640,matched_rows=c['matched'],convergence_established=False)
print('Root closed two complete internal pairs; no formal reward or candidate claim.')
