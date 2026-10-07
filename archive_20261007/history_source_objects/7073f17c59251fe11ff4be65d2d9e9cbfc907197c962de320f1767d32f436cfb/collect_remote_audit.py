"""Collect original-byte audit receipts and inspect only its recorded process."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent));from remote import SSH_OPTIONS,HOST
RROOT='/home/ubuntu/ai_gt_gpu_20261003/study_energy_v2/independent_audit'
script=f'''import pathlib,json,psutil,hashlib
r=pathlib.Path({RROOT!r});v={{'started':False,'files':{{}}}}
for name in ['AUDIT_DRIVER.json','AUDIT_COMPLETED.json','AUDIT_FAILED.json','PROGRESS.json']:
 if (r/name).exists():v['files'][name]=hashlib.sha256((r/name).read_bytes()).hexdigest()
if (r/'AUDIT_DRIVER.json').exists():
 v['started']=True;d=json.loads((r/'AUDIT_DRIVER.json').read_text());v['identity']=d
 try:
  p=psutil.Process(d['pid']);v['identity_exact_alive']=p.create_time()==d['created'] and p.exe()==d['exe'] and p.cmdline()==d['cmdline']
 except psutil.Error:v['identity_exact_alive']=False
v['complete']='AUDIT_COMPLETED.json' in v['files'];v['failed']='AUDIT_FAILED.json' in v['files']
print(json.dumps(v))
'''
response=subprocess.run(['ssh',*SSH_OPTIONS,HOST,'/home/ubuntu/ai_gt_gpu_20261003_venv/bin/python -'],
 input=script.encode('utf-8'),capture_output=True,check=True,timeout=60)
status=json.loads(response.stdout)
if status['files']:
 local=ROOT/'independent_audit';local.mkdir(exist_ok=True)
 for name,expected in status['files'].items():
  destination=local/name
  subprocess.run(['scp',*SSH_OPTIONS,HOST+':'+RROOT+'/'+name,str(destination)],
      capture_output=True,check=True,timeout=90)
  actual=hashlib.sha256(destination.read_bytes()).hexdigest()
  # PROGRESS can advance between snapshot and download. Terminal receipts must
  # match their original remote bytes exactly; never normalize receipt newlines.
  if name!='PROGRESS.json' and actual!=expected:raise RuntimeError('Audit receipt changed in transport: '+name)
 if status['complete']:
  audit=json.loads((local/'AUDIT_COMPLETED.json').read_text())
  assert audit['passed'] and audit['plan_sha256']==hashlib.sha256((ROOT/'AUDIT_PLAN.json').read_bytes()).hexdigest()
  assert audit['audit_source_sha256']==hashlib.sha256((ROOT/'audit_saved_energy.py').read_bytes()).hexdigest()
  status['saved_decoders_exact']=len(audit['rows'])
  status['optimizer_updates']=audit['optimizer_updates_executed']
status['full_training_trajectories_reconstructed']=False
(ROOT/'AUDIT_CURRENT_STATUS.json').write_text(json.dumps(status,indent=2)+'\n',encoding='utf-8')
print(json.dumps({k:v for k,v in status.items() if k not in ('files','identity')}))
