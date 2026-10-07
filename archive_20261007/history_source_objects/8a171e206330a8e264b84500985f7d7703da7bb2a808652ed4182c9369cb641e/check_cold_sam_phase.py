"""Read only this unique pair's own receipts/process identity; no models/GT/GPU."""
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
TASK=Path(r'D:\AI+钢铁\research\gpu_breakthrough_20261003')
sys.path.insert(0,str(TASK))
from remote import run
import runtime_common as common
RROOT='/home/ubuntu/ai_gt_gpu_20261003/cold_sam_f0_v1'

def main():
    if sys.executable.lower()!=r'D:\python\python.exe'.lower():raise ValueError('Existing Dpython only')
    launch=common.read(HERE/'LAUNCH.json')
    script=f'''import hashlib,json,os
from pathlib import Path
root=Path({RROOT!r});output=root/'research_run_v1'
names=['CONTROLLER_STARTED.json','RESULT.json','FAILED.json']
names += [m+'_CHILD_PLANNED.json' for m in ['rho0_doublepass','sam_rho005']]
names += [m+'_CHILD_VERIFIED.json' for m in ['rho0_doublepass','sam_rho005']]
names += [m+'_SAVED_DECODERS_VERIFIED.json' for m in ['rho0_doublepass','sam_rho005']]
receipts={{}}
for name in names:
 p=output/name
 if p.is_file():
  b=p.read_bytes();receipts[name]=dict(sha256=hashlib.sha256(b).hexdigest(),receipt=json.loads(b))
for method in ['rho0_doublepass','sam_rho005']:
 for name in ['PID.json','CHECKPOINTS.json','RESULT.json','FAILED.json']:
  p=output/method/name
  if p.is_file():
   b=p.read_bytes();receipts[method+'/'+name]=dict(sha256=hashlib.sha256(b).hexdigest(),receipt=json.loads(b))
own_live={{}}
if 'CONTROLLER_STARTED.json' in receipts:
 r=receipts['CONTROLLER_STARTED.json']['receipt']
 ident=r.get('own_process',r.get('own_identity',r.get('identity',{{}})))
 pid=ident.get('pid')
 if pid is not None:
  assert pid=={launch['native_created_controller_pid']!r}
  p=Path('/proc')/str(pid)
  if p.exists():
   stat=(p/'stat').read_text();tail=stat[stat.rfind(')')+2:].split()
   own_live=dict(pid=pid,start_time_ticks=int(tail[19]),process_state=tail[0],
    actual_command_line=(p/'cmdline').read_bytes().replace(b'\\0',b' ').decode(),
    executable=os.readlink(p/'exe') if (p/'exe').exists() else None)
   own_live['same_created_process']=own_live['start_time_ticks']==ident['start_time_ticks']
  else:own_live=dict(pid=pid,currently_exists=False)
print(json.dumps(dict(receipts=receipts,own_controller_live=own_live)))
'''
    data=json.loads(run('python3 -',script,timeout=30).decode('utf-8'))
    receipts=data['receipts']
    status='failed_protocol_not_model_negative' if 'FAILED.json' in receipts else ('completed_6_saved_audits_pending_root_metrics' if 'RESULT.json' in receipts else 'running')
    record=dict(schema='cold_sam_fixed_f0_state_snapshot_v1',observed_at_utc=datetime.now(timezone.utc).isoformat(),
        active_phase='cold_sam_f0_v1',status=status,remote_root=RROOT,remote_output=RROOT+'/research_run_v1',
        local_freeze=str(HERE/'FREEZE.json'),freeze_sha256=common.sha(HERE/'FREEZE.json'),
        own_controller_live=data['own_controller_live'],receipts=receipts,
        research_scores_read=False,query_truth_read=False,no_extra_research_authorized=True,
        full_Dream_RSI_claimed=False)
    accounting=HERE/'FAILED_PAIR_ACTUAL_UPDATE_ACCOUNTING.json'
    if accounting.exists():
        record['failed_pair_actual_update_accounting']=common.read(accounting)
        record['failed_pair_actual_update_accounting_sha256']=common.sha(accounting)
    common.write(HERE/'STATE.json',record)
    print(json.dumps(dict(status=status,local_state=str(HERE/'STATE.json'),
        own_controller_live=data['own_controller_live'],receipt_names=list(receipts))))

if __name__=='__main__':main()
