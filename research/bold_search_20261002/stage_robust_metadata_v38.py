"""Current status records; no private tensors or row data in public metadata."""
from datetime import datetime
from common import ROOT,read,write,sha
p=ROOT/'robust_origin_v38';s=ROOT/'robust_adaptation_v38'
assert read(p/'ACTUAL_PRE_FREEZE_GATE.json')['passed']
write(s/'READY.json',dict(passed=True,source_sha256=sha(s/'model.py'),tests=read(s/'TESTS.json'),
    actual_FIT_gate_sha256=sha(p/'ACTUAL_PRE_FREEZE_GATE.json'),source_only=True,
    engineering_not_score_evidence=True))
assert not (p/'DRIVER.json').exists() and not (p/'REPORT.json').exists()
write(p/'AUDIT_PLAN.json',dict(created=datetime.now().astimezone().isoformat(),
    fixed_full_inner_reconstructions=['B_time_l2','B_time_robust_implicit','B_dual_robust_implicit'],
    folds=['dev0','dev1','dev2'],representative_full_trajectory_count=9,
    chosen_before_training=True,chosen_before_any_new_outer_metric=True,
    engineering_artifact_audit_not_scientific_candidate_selection=True,
    all_saved_artifacts_and_heads_checked=True,all_full_trajectories_rebuilt=False))
proposal=read(ROOT/'ROBUST_CONDITIONAL_HEAD_PROPOSAL.json')
proposal.update(status='all_engineering_and_actual_FIT_gates_passed_pending_independent_freeze',
    actual_FIT_gate_sha256=sha(p/'ACTUAL_PRE_FREEZE_GATE.json'),actual_short_FIT_fits=18,
    primitive_checks=6,model_tests=7,training_started=False)
write(ROOT/'ROBUST_CONDITIONAL_HEAD_PROPOSAL.json',proposal)
print(dict(READY=True,actual_FIT_fits=18,training_started=False))
