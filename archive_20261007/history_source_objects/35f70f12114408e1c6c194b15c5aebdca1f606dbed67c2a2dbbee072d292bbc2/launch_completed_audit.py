"""Launch one independent decoder audit only after the immutable batch ends."""
import json
import subprocess
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent));from remote import SSH_OPTIONS,HOST
sys.path.insert(0,str(ROOT/'source'));from engine import sha,write
RROOT='/home/ubuntu/ai_gt_gpu_20261003/study_energy_v2'
PY='/home/ubuntu/ai_gt_gpu_20261003_venv/bin/python'

def rpc(script):
    response=subprocess.run(['ssh',*SSH_OPTIONS,HOST,PY+' -'],input=script.encode('utf-8'),
        capture_output=True,timeout=60,check=True)
    return json.loads(response.stdout)

def main():
    if not (ROOT/'COMPLETED.json').exists():
        print(json.dumps(dict(launched=False,reason='Training is active; do not add an audit GPU worker')))
        return
    done=json.loads((ROOT/'COMPLETED.json').read_text())
    assert done['active_workers']==done['queued']==0
    assert not (ROOT/'CONTROLLER_FAILED.json').exists()
    if (ROOT/'AUDIT_LAUNCH.json').exists():
        print(json.dumps(dict(launched=False,reason='Audit launch already recorded; inspect its real identity/markers')))
        return
    freeze=json.loads((ROOT/'FREEZE.json').read_text())
    assert freeze['source_hashes']=={n:sha(ROOT/'source'/n) for n in freeze['source_hashes']}
    segments=[]
    for path in sorted((ROOT/'results').glob('*/RESULT.json')):
        result=json.loads(path.read_text()); job=ROOT/'jobs'/f"{result['id']}.json"
        assert sha(job)==result['job_sha256']
        segments.append(dict(out=RROOT+'/results/'+result['id'],
            result_sha256=sha(path),job_sha256=sha(job)))
    if not segments: raise RuntimeError('No completed segment to audit')
    audit=ROOT/'audit_saved_energy.py'
    plan=dict(schema='conditional_energy_saved_audit_v1',
        all_training_workers_completed_or_terminal=True,segments=segments,
        source_hashes=freeze['source_hashes'],freeze_sha256=sha(ROOT/'FREEZE.json'),
        audit_source_sha256=sha(audit),query_truth_uploaded=False)
    write(ROOT/'AUDIT_PLAN.json',plan)
    # A previous unknown launch outcome must be inspected, never started twice.
    paths={k:v.get('active_out') for k,v in done['chains'].items() if v.get('active_out')}
    checked=rpc(f'''import pathlib,json,psutil
r=pathlib.Path({RROOT!r});audit=r/'independent_audit'
for name in ['AUDIT_DRIVER.json','AUDIT_FAILED.json','AUDIT_COMPLETED.json','AUDIT_LAUNCH.lock']:
 if (audit/name).exists(): raise RuntimeError('Existing audit marker: '+name)
for folder in {paths!r}.values():
 p=pathlib.Path(folder)
 if (p/'DRIVER.json').exists():
  d=json.loads((p/'DRIVER.json').read_text())
  try:
   q=psutil.Process(d['pid'])
   if q.create_time()==d['created'] and q.exe()==d['exe'] and q.cmdline()==d['cmdline']:raise RuntimeError('Own training worker still alive')
  except psutil.Error:pass
print(json.dumps(dict(no_own_training_worker_alive=True,no_audit_started=True)))
''')
    for path in (audit,ROOT/'AUDIT_PLAN.json'):
        subprocess.run(['scp',*SSH_OPTIONS,str(path),HOST+':'+RROOT+'/'+path.name],
                       capture_output=True,check=True,timeout=90)
    launched=rpc(f'''import os,json,pathlib,subprocess,hashlib
root=pathlib.Path({RROOT!r});out=root/'independent_audit';out.mkdir(exist_ok=True)
for file,expected in {[(audit.name,sha(audit)),('AUDIT_PLAN.json',sha(ROOT/'AUDIT_PLAN.json'))]!r}:
 assert hashlib.sha256((root/file).read_bytes()).hexdigest()==expected
for marker in ['AUDIT_DRIVER.json','AUDIT_FAILED.json','AUDIT_COMPLETED.json']:
 if (out/marker).exists():raise RuntimeError('Existing audit preserved')
fd=os.open(out/'AUDIT_LAUNCH.lock',os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd)
log=open(out/'audit.log','ab')
p=subprocess.Popen([{PY!r},'-B',str(root/{audit.name!r}),'--plan',str(root/'AUDIT_PLAN.json')],
 stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True,
 env=dict(os.environ,OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',CUBLAS_WORKSPACE_CONFIG=':4096:8'))
print(json.dumps(dict(pid=p.pid,remote_audit_folder=str(out),source_sha256={sha(audit)!r},plan_sha256={sha(ROOT/'AUDIT_PLAN.json')!r})))
''')
    write(ROOT/'AUDIT_LAUNCH.json',dict(**launched,prelaunch_check=checked,
        actual_identity_must_be_read_from_remote_AUDIT_DRIVER=True))
    print(json.dumps(dict(launched=True,pid=launched['pid'],optimizer_updates=0)))

if __name__=='__main__':main()
