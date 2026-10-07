"""Update mutable metadata from the exact corrected official/root receipts."""
from pathlib import Path
import json,hashlib,uuid
from datetime import datetime,timezone
HERE=Path(__file__).resolve().parent;TASK=Path(r'D:\AI+钢铁\research\gpu_breakthrough_20261003')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
official=TASK/'OFFICIAL_DAILY_QUOTA_DEADLINE_VERIFIED_20261003.json'
human=TASK/'USER_DAILY_FIVE_SUBMISSIONS_DEADLINE_20261003.json'
assert sha(official)=='44c5a51779451e3be3a1092dbbc081c9fcb41efcad3a5773a45e4dc6a8cfbb52'
assert sha(human)=='3498c63d4d08f2d510ff2b52e90243417decb61506e8b187a5a82aed68cbb3ca'
value=json.loads(official.read_text(encoding='utf-8'));stamp=datetime.now(timezone.utc).isoformat()
immutable=[official,human,HERE.parent/'MODEL_SELECTED_NEXT_MECHANISM_PROPOSAL.json',HERE/'RAW_COORDINATE_AMENDMENT.json',
 TASK/'model_dream_cycle_v1/FREEZE_v3.json',TASK/'model_dream_cycle_v1/reviews/ROOT_MODEL_DREAM_BATCH_CLOSED.json',
 TASK/'model_dream_cycle_v1/diagnostic_time_mini_v1/ROOT_DIAGNOSTIC_READY_REVIEW.json']
before={str(p):sha(p) for p in immutable}
out=HERE/('metadata_daily_quota_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'_'+uuid.uuid4().hex);out.mkdir()
for name in ('CURRENT_STATE.json','SETTINGS.json'):
 p=TASK/name;current=json.loads(p.read_text(encoding='utf-8'));(out/('BEFORE_'+name)).write_bytes(p.read_bytes())
 assert current['diagnostic_status']=='export_ready_not_uploaded'
 current.update(metadata_updated_at_utc=stamp,competition_submission_total_quota_reported_by_user=None,
  competition_daily_submission_quota=5,competition_submission_usage_report_date='2026-10-03',
  competition_today_used_human_reported=0,competition_today_remaining_human_reported=5,
  competition_account_counter_live_verified=False,competition_submissions_used=None,competition_submissions_remaining=None,
  competition_results_deadline_local=value['results_deadline_local'],competition_code_deadline_local=value['code_deadline_local'],
  competition_final_score_rule=value['final_score_rule'],competition_daily_reset_exact_time=None,
  latest_user_daily_quota_directive=str(human),latest_user_daily_quota_directive_sha256=sha(human),
  official_quota_deadline_proof=str(official),official_quota_deadline_proof_sha256=sha(official),
  reserve_slot_only_to_restore_best_required=False,automatic_competition_upload=False,
  diagnostic_recommended_for_submission=False,diagnostic_recommendation='withdrawn_due_to_low_information_value')
 pending=p.with_name(p.name+'.daily_quota_pending');assert not pending.exists()
 pending.write_text(json.dumps(current,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');pending.replace(p)
sup=TASK/'SUPERVISOR.txt';(out/'BEFORE_SUPERVISOR.txt').write_bytes(sup.read_bytes())
header=(f'CURRENT VERIFIED DAILY QUOTA/DEADLINE ({stamp})\n'
 'Official daily quota5; stage highest score is retained. Results deadline2026-10-05 20:00 Asia/Shanghai; code deadline2026-10-07 23:59.\n'
 'Today2026-10-03 used0/remaining5 is human reported, not an independently checked live account counter. Exact daily reset time unknown.\n'
 f'Official proof: {official}\nSHA256: {sha(official)}\n'
 f'Latest user directive: {human}\nSHA256: {sha(human)}\n'
 'This corrects earlier total-five interpretation. A lower later score does not replace stage highest; no slot solely for restoring best is required.\n'
 'The preserved Mini diagnostic is export_ready_not_uploaded, recommendedfalse for low information value; official score=null and no automatic upload.\n'
 'Closed fold research102000 and fullFIT diagnostic2000 remain separate. SCARF production engineering is not a live scientific launch.\n\n----- PRESERVED PRIOR SUPERVISION -----\n')
sup.write_text(header+sup.read_text(encoding='utf-8'),encoding='utf-8')
after={str(p):sha(p) for p in immutable};assert before==after
receipt=dict(schema='daily_quota_verified_mutable_metadata_v1',at_utc=stamp,immutable_before=before,immutable_after=after,
 metadata_hashes={n:sha(TASK/n) for n in ('CURRENT_STATE.json','SETTINGS.json','SUPERVISOR.txt')},training_audit_upload_actions=0)
p=out/'RECEIPT.json';p.write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps(dict(path=str(p),sha256=sha(p)),ensure_ascii=False))
