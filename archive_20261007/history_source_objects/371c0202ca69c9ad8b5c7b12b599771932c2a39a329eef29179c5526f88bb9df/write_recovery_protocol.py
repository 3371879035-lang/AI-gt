"""Prepare concrete residual-budget protocol for independent root review."""
from datetime import datetime,timezone
import json
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'cold_sam_v1'
TASK=Path(r'D:\AI+钢铁\research\gpu_breakthrough_20261003')
sys.path.insert(0,str(OLD))
import runtime_common as c
if sys.executable.lower()!=r'D:\python\python.exe'.lower():raise ValueError('Existing Dpython only')
from instrumented_sam_worker import CAPSULE_SHA,FREEZE_SHA,RECOVERY_OUTPUT
source=HERE/'instrumented_sam_worker.py'
preflight=HERE/'LOCAL_PREFLIGHT_CPU_v2.json'
negative=HERE/'NEGATIVE_GUARD_MATH_CHECK_v2.json'
if not c.read(preflight)['passed'] or not c.read(negative)['passed'] \
        or c.read(preflight)['observer_source_sha256']!=c.sha(source) \
        or c.read(negative)['observer_source_sha256']!=c.sha(source):
    raise ValueError('Actual observer math/isolation source binding differs')
protocol=dict(schema='SAM_zero_update_monitored_recovery_protocol_v1',
 status='ready_for_root_review_not_authorized_recovery_execution',created_at_utc=datetime.now(timezone.utc).isoformat(),
 reason='Original SAM exited at FIT guard before model construction; original numerical cause not captured and remains unknown.',
 original_capsule_manifest_sha256=CAPSULE_SHA,original_freeze_sha256=FREEZE_SHA,
 original_root_closed_review_sha256=c.ROOT_CLOSED_SHA,
 original_proposal_sha256=c.sha(HERE.parent/'MODEL_SELECTED_NEXT_MECHANISM_PROPOSAL.json'),
 observer_source_path=str(source),observer_source_sha256=c.sha(source),
 evidence_paths={n:str(OLD/n) for n in ['FAILED_PAIR_ACTUAL_UPDATE_ACCOUNTING.json','SAM_CHILD_START_FAILURE_LOG.json',
  'EXACT_WORKER_PACKET_PATH_DIAGNOSTIC_REMOTE_v2.json']},
 evidence_hashes={n:c.sha(OLD/n) for n in ['FAILED_PAIR_ACTUAL_UPDATE_ACCOUNTING.json','SAM_CHILD_START_FAILURE_LOG.json',
  'EXACT_WORKER_PACKET_PATH_DIAGNOSTIC_REMOTE_v2.json']},
 passed_checks=dict(local_positive_CPU_preflight=str(preflight),local_positive_CPU_preflight_sha256=c.sha(preflight),
  local_negative_guard_math=str(negative),local_negative_guard_math_sha256=c.sha(negative),
  negative_exact_original_exception=True,negative_original_two_log_ops_captured=True,
  Tensor_log_restored_on_exception=True,CPU_tensor_and_numpy_Torch_RNG_unchanged=True,
  original_guard_tolerance_64eps_unchanged=True,model_constructed=False,optimizer_updates=0,backward_calls=0),
 original_source_graph=dict(load_runtime=['numpy','torch','source_engine','sam_engine'],
  before_validation_method_or_rho_used=False,first_model_import='FreshTraining.__init__ after second original validate_packet',
  initialization='Original torch CPU/CUDA manual_seed263003 after both guards; original worker verifies actual CUDA gate init hash',
  initializer_expected_sha256='52a35c1f7e799e4a685b368ef5b6926a5f37813546bdd48ff25f9f8bdb0dcce3',
  observer_no_seed_no_random_draw=True,original_train_loss_optimizer_sampler_RNG_restore_not_replaced=True,
  monkeypatch_scope='base.validate_packet delegates to original; torch.Tensor.log observer only during original guard, original kernel/result returned, restored before any model training',
  actual_original_two_log_outputs_captured=True,no_precompute_log_before_original_guard=True,
  scalar_libm_only_additional_fail_closed_check=True,original_failure_never_overridden_by_scalar_pass=True),
 fixed_recovery=dict(method='sam_rho005',rho=.05,seed=263003,device='cuda:0',threads=2,
  FIT_rows=1468,query_rows=368,target_steps=1000,remaining_updates=1000,remaining_backward_calls=2000,
  checkpoint_points=[0,500,1000],fresh_only=True,resume=False,rho0_rerun=False,
  original_1000_rho0_updates_reused=True,global_pair_cap=2000,automatic_retry=False,
  primary_endpoint=1000,secondary_endpoint=500,query_truth_absent=True,no_best_epoch=True,
  saved_audits_required=3,saved_audit_updates=0,output=RECOVERY_OUTPUT,
  original_source_capsule_freeze_packet_config_unchanged=True,root_review_required_before_unique_recovery_dispatch=True),
 approval_contract=dict(schema='authorized_monitored_zero_update_SAM_recovery_v1',authorized=True,
  original_capsule_manifest_sha256=CAPSULE_SHA,original_freeze_sha256=FREEZE_SHA,
  observer_source_sha256=c.sha(source),method='sam_rho005',seed=263003,target_steps=1000,
  remaining_updates=1000,checkpoint_points=[0,500,1000],fresh_only=True,rho0_rerun=False,
  automatic_retry=False,query_truth_absent=True,output=RECOVERY_OUTPUT,original_cause_unknown=True,
  guard_tolerance_unchanged=True,root_review=dict(path='ABSOLUTE_REVIEW_PATH_SET_BY_ROOT',sha256='REVIEW_SHA_SET_BY_ROOT')),
 actual_execution=dict(recovery_source_staged=False,remote_observer_preflight_performed=False,
  research_recovery_dispatched=False,scientific_pair_complete=False,quality_scores_read=False),
 no_new_algorithm_or_full_Dream_claim=True)
c.write(HERE/'SAM_MONITORED_RECOVERY_PROTOCOL.json',protocol)
current=c.read(TASK/'CURRENT_STATE.json')
if current['active_phase']!='cold_sam_f0_v1':raise ValueError('Do not overwrite another active phase')
current['latest_user_model_led_GPU_directive']=str(TASK/'USER_MODEL_LED_GPU_DIRECTIVE_20261003_1710.json')
current['SAM_recovery_protocol']=str(HERE/'SAM_MONITORED_RECOVERY_PROTOCOL.json')
current['SAM_recovery_protocol_sha256']=c.sha(HERE/'SAM_MONITORED_RECOVERY_PROTOCOL.json')
current['SAM_recovery_research_started']=False
c.write(TASK/'CURRENT_STATE.json',current)
print(json.dumps(dict(protocol=str(HERE/'SAM_MONITORED_RECOVERY_PROTOCOL.json'),protocol_sha256=c.sha(HERE/'SAM_MONITORED_RECOVERY_PROTOCOL.json'),observer_source_sha256=c.sha(source))))
