"""Update mutable supervision metadata from actual files, preserving prior state."""
from pathlib import Path
import argparse,json,time
from datetime import datetime,timezone
import deploy as d

ROOT=d.ROOT/'architecture_learning'
p=argparse.ArgumentParser();p.add_argument('--status',required=True);p.add_argument('--workers',type=int,default=0);p.add_argument('--authority');a=p.parse_args()
now=datetime.now(timezone.utc).isoformat()
state_path=d.ROOT/'CURRENT_STATE.json'
old=d.read(state_path)
history=d.ROOT/'status_history';history.mkdir(exist_ok=True)
d.write(history/(str(time.time_ns())+'.json'),old)
reflection_rows=[]
if (ROOT/'REFLECTIONS.jsonl').exists():
    reflection_rows=[json.loads(x) for x in (ROOT/'REFLECTIONS.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()]
state={'updated_utc':now,'latest_completed_method':'log_coordinate',
 'latest_completed_authority':str(d.ROOT/'log_coordinate/ROOT_PAIRED_REVIEW.json'),
 'latest_completed_authority_sha256':d.sha(d.ROOT/'log_coordinate/ROOT_PAIRED_REVIEW.json'),
 'active_phase':'architecture_learning','status':a.status,
 'active_workers_at_last_verified_collection':a.workers,'queued_workers':0,
 'architecture_search':{'proposal':str(ROOT/'PROPOSAL.json'),'sha256':d.sha(ROOT/'PROPOSAL.json'),
 'status':a.status,'root':str(ROOT),'freeze':str(ROOT/'FREEZE.json') if (ROOT/'FREEZE.json').exists() else None,
 'source_implemented':[x.name for x in (ROOT/'source').glob('nas_*.py')],
 'actual_checks':{x.name:d.read(x) for x in (ROOT/'source').glob('*CHECKS.json')}},
 'authority':a.authority,'new_qualified_zip':None,'automatic_next_phase_launch':False,
 'deadline_and_reflection_authority':str(ROOT/'DEADLINE_AND_REFLECTION.json'),
 'deadline_and_reflection_sha256':d.sha(ROOT/'DEADLINE_AND_REFLECTION.json'),
 'reflection_log':str(ROOT/'REFLECTIONS.jsonl'),
 'last_root_curve_review_utc':reflection_rows[-1]['created_utc'] if reflection_rows else d.read(d.ROOT/'log_coordinate/ROOT_PAIRED_REVIEW.json')['created_utc'],
 'GPU_lease_expiry_user_reported':'2026-10-04T12:00:00+08:00',
 'new_admission_cutoff':'2026-10-04T10:00:00+08:00','new_update_cutoff':'2026-10-04T11:00:00+08:00',
 'local_delivery_target':'2026-10-04T11:30:00+08:00',
 'closed_remote_backup':str(d.ROOT/'session_recovery/LATEST.json')}
d.write(state_path,state)
groot=Path(r'D:\AI+钢铁\research\gpu_breakthrough_20261003')
g=d.read(groot/'CURRENT_STATE.json')
g.update(cross_project_latest_authority=str(state_path),cross_project_latest_authority_sha256=d.sha(state_path),
 cross_project_gpu_phase_status=a.status,cross_project_current_worker_count=a.workers,
 cross_project_next_source_status=a.status,cross_project_updated_utc=now)
d.write(groot/'CURRENT_STATE.json',g)
print(json.dumps({'status':a.status,'workers':a.workers,'authority':str(state_path)}))
