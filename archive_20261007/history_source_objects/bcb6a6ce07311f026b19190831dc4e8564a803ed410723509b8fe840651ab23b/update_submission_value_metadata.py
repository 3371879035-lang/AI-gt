"""Preserve ready artifact; withdraw recommendation from exact new root proof."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,uuid
HERE=Path(__file__).resolve().parent;TASK=Path(r'D:\AI+钢铁\research\gpu_breakthrough_20261003')
DIAG=TASK/'model_dream_cycle_v1/diagnostic_time_mini_v1'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
human=TASK/'USER_FIVE_SUBMISSION_VALUE_GATE_20261003.json';withdraw=DIAG/'ROOT_SUBMISSION_RECOMMENDATION_WITHDRAWN.json'
assert sha(human)=='8b471f2edb4eb7b1b453ccf8aff404a22127a43a74f26b01b45df099101d694b'
assert sha(withdraw)=='0e7e52402c3f3fc435dc770b68f24fdd4e1ecb66a54f7ec73c3b2f066ecd4d36'
preserved=[human,withdraw,DIAG/'ROOT_DIAGNOSTIC_READY_REVIEW.json',DIAG/'FULLFIT_FREEZE.json',DIAG/'DIAGNOSTIC_DELIVERY.json',
 TASK/'model_dream_cycle_v1/FREEZE_v3.json',TASK/'model_dream_cycle_v1/reviews/ROOT_MODEL_DREAM_BATCH_CLOSED.json',
 HERE.parent/'MODEL_SELECTED_NEXT_MECHANISM_PROPOSAL.json',HERE/'RAW_COORDINATE_AMENDMENT.json']
before={str(p):sha(p) for p in preserved};stamp=datetime.now(timezone.utc).isoformat()
out=HERE/('metadata_value_gate_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'_'+uuid.uuid4().hex);out.mkdir()
for name in ('CURRENT_STATE.json','SETTINGS.json'):
 p=TASK/name;value=json.loads(p.read_text(encoding='utf-8'));assert value['diagnostic_status']=='export_ready_not_uploaded'
 (out/('BEFORE_'+name)).write_bytes(p.read_bytes())
 value.update(metadata_updated_at_utc=stamp,diagnostic_recommended_for_submission=False,
    diagnostic_recommendation='withdrawn_due_to_low_information_value',diagnostic_recommendation_withdrawn_root_proof=str(withdraw),
    diagnostic_recommendation_withdrawn_root_proof_sha256=sha(withdraw),
    latest_user_submission_value_gate=str(human),latest_user_submission_value_gate_sha256=sha(human),
    competition_submission_total_quota_reported_by_user=5,competition_submissions_used=None,competition_submissions_remaining=None,
    official_feedback_required_to_be_materially_informative=True,diagnostic_official_score=None,
    diagnostic_submission_in_flight=False,automatic_competition_upload=False,
    next_phase_research_does_not_wait_for_official_diagnostic_feedback=True)
 tmp=p.with_name(p.name+'.submission_value_pending');assert not tmp.exists()
 tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');tmp.replace(p)
sup=TASK/'SUPERVISOR.txt';(out/'BEFORE_SUPERVISOR.txt').write_bytes(sup.read_bytes())
header=(f'CURRENT SUBMISSION INFORMATION-VALUE GATE ({stamp})\n'
 'ONE Mini diagnostic remains export_ready_not_uploaded and QA valid. Recommended_for_submission=false; recommendation withdrawn_due_to_low_information_value.\n'
 f'Root recommendation authority: {withdraw}\nSHA256: {sha(withdraw)}\n'
 f'Human five-submission/material-information constraint: {human}\nSHA256: {sha(human)}\n'
 'Total quota reported5; actual used/remaining unknown. Do not claim5remaining. Official score=null; no upload, no delete/source change.\n'
 'Next SCARF local source/packet/worker/controller engineering continues independently of official feedback; still0scientific/0CUDA updates and no new research launch.\n'
 'Closed102000 fold research and diagnostic2000fullFIT budgets stay separate. All ready/oldfreeze/source preserved.\n\n----- PRESERVED PRIOR SUPERVISION -----\n')
sup.write_text(header+sup.read_text(encoding='utf-8'),encoding='utf-8')
after={str(p):sha(p) for p in preserved};assert before==after
receipt=dict(schema='submission_value_gate_mutable_metadata_v1',at_utc=stamp,human_constraint_sha256=sha(human),withdrawal_sha256=sha(withdraw),
    recommended_for_submission=False,ready_status_preserved='export_ready_not_uploaded',official_score=None,
    total_quota_reported=5,used=None,remaining=None,immutable_before=before,immutable_after=after,
    metadata_hashes={n:sha(TASK/n) for n in ('CURRENT_STATE.json','SETTINGS.json','SUPERVISOR.txt')},training_audit_or_upload_actions=0)
(out/'RECEIPT.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps(dict(path=str(out/'RECEIPT.json'),sha256=sha(out/'RECEIPT.json')),ensure_ascii=False))
