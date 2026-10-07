"""Read only this controller/worker identities and aggregate dedicated GPU."""
import json
import sys
import subprocess
import hashlib
from pathlib import Path
from datetime import datetime,timezone
import psutil
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from remote import SSH_OPTIONS, HOST
state=json.loads((ROOT/'STATE.json').read_text())
driver=json.loads((ROOT/'DRIVER.json').read_text())
try:
 p=psutil.Process(driver['pid'])
 controller_exact=p.create_time()==driver['created'] and p.exe()==driver['exe'] and p.cmdline()==driver['cmdline']
except psutil.Error:
 controller_exact=False
normal_complete=(ROOT/'COMPLETED.json').exists() and not (ROOT/'CONTROLLER_FAILED.json').exists()
freeze=json.loads((ROOT/'FREEZE.json').read_text())
source_exact=all(hashlib.sha256((ROOT/'source'/name).read_bytes()).hexdigest()==h
 for name,h in freeze['source_hashes'].items())
assert source_exact,'Frozen training source changed'
paths={k:v['active_out'] for k,v in state['chains'].items() if v['status']=='running'}
script=f'''import pathlib,json,psutil,subprocess,hashlib
remote_root=pathlib.Path('/home/ubuntu/ai_gt_gpu_20261003/study_energy_v2')
remote_source_exact=all(hashlib.sha256((remote_root/'source'/name).read_bytes()).hexdigest()==h
 for name,h in {freeze['source_hashes']!r}.items())
workers={{}}
for name,folder in {paths!r}.items():
 out=pathlib.Path(folder);item={{}}
 if (out/'DRIVER.json').exists():
  d=json.loads((out/'DRIVER.json').read_text());item['identity']=d
  try:
   p=psutil.Process(d['pid']);item['identity_exact']=p.create_time()==d['created'] and p.exe()==d['exe'] and p.cmdline()==d['cmdline']
  except psutil.Error:item['identity_exact']=False
 for field,file in [('progress','PROGRESS.json'),('failure','FAILED.json'),('result','RESULT.json')]:
  if (out/file).exists():item[field]=json.loads((out/file).read_text())
 workers[name]=item
gpu=subprocess.run(['nvidia-smi','--query-gpu=name,utilization.gpu,memory.used,memory.total','--format=csv,noheader'],capture_output=True,text=True,check=True).stdout.strip()
print(json.dumps(dict(workers=workers,aggregate_gpu=gpu,remote_frozen_source_exact=remote_source_exact)))
'''
response=subprocess.run(['ssh',*SSH_OPTIONS,HOST,'/home/ubuntu/ai_gt_gpu_20261003_venv/bin/python -'],
 input=script.encode('utf-8'),capture_output=True,timeout=60,check=True)
live=json.loads(response.stdout)
assert live['remote_frozen_source_exact'],'Remote frozen training source changed'
live.update(captured_at_utc=datetime.now(timezone.utc).isoformat(),controller_identity_exact=controller_exact,
            controller_normal_complete=normal_complete,
            controller_interrupted_unexplained=not controller_exact and not normal_complete,
            local_queued=state['queued'],source_immutable=source_exact)
(ROOT/'ROOT_LIVE_SNAPSHOT.json').write_text(json.dumps(live,indent=2)+'\n',encoding='utf-8')
print(json.dumps(dict(controller_identity_exact=controller_exact,controller_normal_complete=normal_complete,
 controller_interrupted_unexplained=not controller_exact and not normal_complete,
 actual_live_workers=sum(v.get('identity_exact',False) for v in live['workers'].values()),
 queued=state['queued'],aggregate_gpu=live['aggregate_gpu'],actual_progress={k:v.get('progress',{}).get('steps') for k,v in live['workers'].items()},
 failures=sum('failure' in v for v in live['workers'].values()))))
