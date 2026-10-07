"""Only mutable task metadata: closed fixed SAM, next pipeline engineering."""
from datetime import datetime,timezone
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
TASK=Path(r'D:\AI+钢铁\research\gpu_breakthrough_20261003')
sys.path.insert(0,str(HERE.parent/'cold_sam_v1'))
import runtime_common as c
if sys.executable.lower()!=r'D:\python\python.exe'.lower():raise ValueError('Existing Dpython only')
closure=HERE/'ROOT_FIXED_PAIRED_SAM_REVIEW.json'
expected='d1702be7f65ab9651d641fe5a5e1090ca203482ed9a390a0f77229377449db2e'
if c.sha(closure)!=expected:raise ValueError('Actual root closure differs')
r=c.read(closure)
if r['status']!='complete_audited_root_closed_rejected_fixed_protocol' or r['actual_pair_AdamW_updates']!=2000 \
        or r['saved_full_state_decoder_audits']!=6 or r['promotion'] is not False:
    raise ValueError('Root closure does not close this rejected exact fixed pair')
for name,digest in r['bindings'].items():
    if c.sha(HERE/name)!=digest:raise ValueError('Root-reviewed completed evidence differs: '+name)
preserved=[HERE/'STATE.json',HERE.parent/'cold_sam_v1/STATE.json',HERE.parent/'cold_sam_v1/FREEZE.json']
before={str(p):c.sha(p) for p in preserved}
current=c.read(TASK/'CURRENT_STATE.json');settings=c.read(TASK/'SETTINGS.json')
if current['active_phase']!='cold_sam_f0_v1' or settings['active_phase']!='cold_sam_f0_v1':
    raise ValueError('Do not overwrite a newly started scientific phase')
c.write(HERE/'PRE_ROOT_CLOSED_CURRENT_STATE.json',current)
c.write(HERE/'PRE_ROOT_CLOSED_SETTINGS.json',settings)
current.update(active_phase_status='root_closed_rejected_fixed_protocol_waiting_new_pipeline_engineering',
    status_authority=str(closure),status_authority_sha256=expected,
    frozen_runtime_state_authority=str(HERE/'STATE.json'),active_phase_root_scientific_review_pending=False,
    active_phase_root_scientific_review_closed=True,
    latest_root_completed_curve_review=str(closure),latest_root_completed_curve_review_sha256=expected,
    SAM_complete_scalar_trace_review=str(HERE/'COMPLETE_SCALAR_TRACE_REVIEW.json'),
    SAM_complete_scalar_trace_review_sha256=c.sha(HERE/'COMPLETE_SCALAR_TRACE_REVIEW.json'),
    SAM_scalar_interpretation=str(HERE/'SCALAR_TRACE_INTERPRETATION.json'),
    active_phase_completed_research_updates_at_snapshot=2000,
    active_phase_actual_research_AdamW_updates=2000,active_phase_actual_research_backward_calls=4000,
    active_phase_saved_audit_completed_count_at_snapshot=6,
    current_worker_count=0,current_queued_count=0,current_worker_count_authority='Completed monitored SAM controller and all six saved proofs, root scientific closure',
    active_phase_worker_count_at_snapshot=0,active_phase_queued_count_at_snapshot=0,
    whole_phase_saved_checkpoints_audited=6,whole_phase_root_review_closed=True,
    fixed_SAM_sign_gate_stop=True,f1_f2_SAM_extension_authorized=False,SAM_parameter_rescue_authorized=False,
    original_FIT_log_failure_cause_unknown=True,original_zero_update_SAM_failure_preserved=True,
    promotion=False,new_official_gain_or_submission_zip=False,
    next_phase_status='independent_model_dream_cycle_v1_engineering_not_training',
    next_phase_selection_origin='independent_research_model_history_primary_source_review',
    next_pipeline_name='model_dream_cycle_v1',next_pipeline_engineering_in_progress=True,
    next_pipeline_GPU_research_training_active=False,next_pipeline_live_policy_adoption_claimed=False,
    next_pipeline_controller_owner='model_led_policy_evolution',
    next_pipeline_model_owner='gpu_next_structure_scout/cold_source_static_guard',
    GPU_research_training_currently_active=False,GPU_port_is_implemented_and_training=False,
    next_phase_GPU_research_running_claimed=False,
    prior_SAM_authorized_fixed_plan=current.get('next_phase_authorized_fixed_plan'),next_phase_authorized_fixed_plan=None,
    metadata_updated_at_utc=datetime.now(timezone.utc).isoformat())
settings.update(active_phase_status=current['active_phase_status'],live_state_authority=str(closure),
    frozen_runtime_state_authority=str(HERE/'STATE.json'),root_closure_sha256=expected,
    fixed_SAM_sign_gate_stop=True,f1_f2_SAM_extension_authorized=False,SAM_parameter_rescue_authorized=False,
    promotion=False,new_submission_zip=False,official_score_claimed=False,
    next_pipeline_name='model_dream_cycle_v1',next_pipeline_engineering_in_progress=True,
    next_pipeline_GPU_training_active=False,next_pipeline_policy_live_adoption=False,
    next_pipeline_controller_owner='model_led_policy_evolution',
    next_pipeline_model_owner='gpu_next_structure_scout/cold_source_static_guard')
c.write(TASK/'CURRENT_STATE.json',current);c.write(TASK/'SETTINGS.json',settings)
old=(TASK/'SUPERVISOR.txt').read_text(encoding='utf-8')
(HERE/'PRE_ROOT_CLOSED_SUPERVISOR.txt').write_text(old,encoding='utf-8')
header=f'''CURRENT SCIENTIFIC AUTHORITY ({current['metadata_updated_at_utc']}):
Fixed cold_sam_f0_v1 is complete, six-saved-point audited and ROOT CLOSED.
Closure: {closure}
Closure SHA256: {expected}
The actual pair is2000 AdamW updates/4000 backward calls, with rho0 existing1000
reused and SAM1000 completed once. Root local fixed-point recomputation found
SAM-minus-rho0 at500=-1.3121465856370662 and at1000=-.0025143250430801345.
The predefined sign gate stops this exact protocol: no f1/f2 extension and no
radius/lr/seed/epoch rescue. No promotion, official gain or submission ZIP.
The complete2000 scalar-trace records are bound and all1000 minibatch hashes
paired exactly; no gradient/radius/restore/budget fault was found. Smaller SAM
gradients do not prove stationarity, flatness, convergence or generalization.
The initial zero-update FIT-log execution failure remains cause unknown and
excluded from model reward. Original frozen STATE/FREEZE/source are unchanged.
Current own worker/queue=0; GPU research is not currently active in this phase.
The independent model_dream_cycle_v1 is under engineering implementation;
its controller owner is model_led_policy_evolution and model owner is the reused
cold_source_static_guard research agent. It is not yet live policy adoption or
GPU research training. Inspect its final source/gates/freeze before future launch.
The next source/direction is chosen by the independent research model using
actual feedback and primary-source/homology review; no fixed-menu/full-Dream
claim is made. All prior completion and failure records remain preserved below.

----- PRESERVED PRIOR SUPERVISION -----
'''
(TASK/'SUPERVISOR.txt').write_text(header+old,encoding='utf-8')
after={str(p):c.sha(p) for p in preserved}
if before!=after:raise ValueError('A preserved STATE/FREEZE changed unexpectedly')
c.write(HERE/'ROOT_CLOSED_METADATA_UPDATED.json',dict(updated_at_utc=current['metadata_updated_at_utc'],
    root_closure_sha256=expected,metadata_paths={n:str(TASK/n) for n in ['CURRENT_STATE.json','SETTINGS.json','SUPERVISOR.txt']},
    metadata_hashes={n:c.sha(TASK/n) for n in ['CURRENT_STATE.json','SETTINGS.json','SUPERVISOR.txt']},
    preserved_STATE_FREEZE_before=before,preserved_STATE_FREEZE_after=after,
    new_model_or_optimizer_work=False,no_query_truth_read=True,next_pipeline_engineering_only=True))
print('CURRENT/SETTINGS/SUPERVISOR now rootclosed-stop fixed SAM, new pipeline engineering only; frozen STATE/FREEZE exact.')
