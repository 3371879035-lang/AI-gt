"""Unique root-authorized observer CUDA preflight, then only missing SAM1000."""
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'cold_sam_v1'
TASK=Path(r'D:\AI+钢铁\research\gpu_breakthrough_20261003')
sys.path.insert(0,str(TASK));sys.path.insert(0,str(OLD))
from remote import run,upload
import runtime_common as c
RPY='/home/ubuntu/ai_gt_gpu_20261003_venv/bin/python'
RROOT='/home/ubuntu/ai_gt_gpu_20261003/cold_sam_f0_v1'
RNEW=RROOT+'/sam_recovery_monitored_v1'

def main():
    if sys.executable.lower()!=r'D:\python\python.exe'.lower():raise ValueError('Existing Dpython only')
    if (HERE/'RECOVERY_STAGING_v2.json').exists():raise FileExistsError('Do not repeat unique staging/preflight/launch')
    if c.sha(HERE/'ROOT_RECOVERY_SOURCE_REVIEW_v2.json')!='f1df044ce4b8a3a94933a36d681a8c81f0e156aa5948a11182e50957a8a8f4c6' \
            or c.sha(HERE/'ROOT_RECOVERY_AUTHORIZATION_v2.json')!='761d32237a9c1c6202fa8fc557035814cb1c4ea244dd7164902e80ed5d093c3e':
        raise ValueError('Actual root conditional authorization differs')
    source=HERE/'instrumented_sam_worker.py';controller=HERE/'recovery_controller.py'
    if c.sha(controller)!='be0fc747c66e9a95d60f8b225d59fd5d5f7941a857eb50c4210f7efce8fa2a57':raise ValueError('Reviewed controller differs')
    if c.sha(source)!='18abe9de573aae04a33a0de5bdec56f926aad4024db770497cf72e2d427dd573':
        raise ValueError('Reviewed observer source changed')
    staging=dict(schema='unique_monitored_SAM_source_staging_v1',own_identity=c.own_identity(),
        created_at_utc=datetime.now(timezone.utc).isoformat(),source_hashes={p.name:c.sha(p) for p in [source,controller]},
        original_authorization_sha256=c.sha(HERE/'ROOT_RECOVERY_AUTHORIZATION_v2.json'),root_review_sha256=c.sha(HERE/'ROOT_RECOVERY_SOURCE_REVIEW_v2.json'),
        remote_new_root=RNEW,original_source_freeze_preserved=True,only_source_and_review_transferred=True,
        query_truth_transferred=False,remaining_updates=1000,no_rho0_rerun=True,no_retry=True)
    c.write(HERE/'RECOVERY_STAGING_v2.json',staging)
    raw=run(RPY+' -X utf8 -B -',f'''import json,sys
from pathlib import Path
root=Path({RROOT!r});sys.path.insert(0,str(root/'capsule'))
import runtime_common as c
c.validate_freeze(root/'capsule',root/'RESEARCH_FREEZE.json')
records=[]
for name,key in [('CONTROLLER_STARTED.json','own_process'),('sam_rho005/PID.json','identity')]:
 r=c.read(root/'research_run_v1'/name);ident=r[key];pid=ident['pid']
 assert pid in (41003,41104), 'Only exact recorded own processes may be checked'
 stat=Path('/proc')/str(pid)/'stat'
 if stat.exists():
  text=stat.read_text();tail=text[text.rfind(')')+2:].split()
  same=int(tail[19])==ident['start_time_ticks']
  assert not same or tail[0]=='Z', 'Recorded own original process still active'
  live=dict(exists=True,same_original_process=same,original_running=False)
 else:live=dict(exists=False,original_running=False)
 records.append(dict(recorded_identity=ident,observed=live))
new=Path({RNEW!r})
assert not new.exists(), 'Preserve existing recovery directory; no staging retry'
new.mkdir()
c.write(new/'RECORDED_OWN_DEAD_PID_CHECK.json',dict(records=records,only_exact_recorded_own_PIDs=True,
 no_signals=True,no_other_process_inspection=True))
print(json.dumps(dict(records=records,only_exact_recorded_own_PIDs=True,remote_new_root=str(new))))
''')
    c.write(HERE/'RECORDED_OWN_DEAD_PID_CHECK.json',json.loads(raw.decode('utf-8')))
    for p in [source,controller,HERE/'ROOT_RECOVERY_SOURCE_REVIEW_v2.json',HERE/'ROOT_RECOVERY_AUTHORIZATION_v2.json']:
        upload(p,RNEW+'/'+p.name)
    raw=run(RPY+' -X utf8 -B -',f'''import json,sys
from pathlib import Path
root=Path({RNEW!r});sys.path.insert(0,{RROOT+'/capsule'!r})
import runtime_common as c
expected={dict(staging['source_hashes'],ROOT_RECOVERY_SOURCE_REVIEW_v2=staging['root_review_sha256'],ROOT_RECOVERY_AUTHORIZATION_v2=staging['original_authorization_sha256'])!r}
for name,digest in expected.items():
 path=root/(name+'.json' if name.startswith('ROOT_') else name)
 assert c.sha(path)==digest, 'New source/review upload bytes differ'
print(json.dumps(dict(source_review_bytes_verified=True)))
''')
    c.write(HERE/'SOURCE_REVIEW_REMOTE_VERIFIED.json',json.loads(raw.decode('utf-8')))
    preflight_command=f'CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 {RPY} -X utf8 -B {RNEW}/instrumented_sam_worker.py --mode preflight --capsule {RROOT}/capsule --output {RNEW}/CUDA_OBSERVER_PREFLIGHT.json --device cuda:0'
    c.write(HERE/'CUDA_OBSERVER_PREFLIGHT_DISPATCH.json',dict(command=preflight_command,research_updates=0,unique=True))
    try:
        run(preflight_command,timeout=60)
        raw=run(RPY+' -X utf8 -B -',f'''from pathlib import Path
import json,hashlib
p=Path({RNEW+'/CUDA_OBSERVER_PREFLIGHT.json'!r});b=p.read_bytes()
print(json.dumps(dict(receipt=json.loads(b),sha256=hashlib.sha256(b).hexdigest())))
''')
        preflight=json.loads(raw.decode('utf-8'))
        c.write(HERE/'CUDA_OBSERVER_PREFLIGHT_REMOTE.json',preflight)
        if not preflight['receipt']['passed'] or preflight['receipt']['observer_source_sha256']!=c.sha(source):
            raise ValueError('Actual source-bound CUDA observer preflight did not pass')
        authorization=c.read(HERE/'ROOT_RECOVERY_AUTHORIZATION_v2.json')
        authorization.update(original_root_authorization_sha256=staging['original_authorization_sha256'],
            recovery_controller_source_sha256=c.sha(controller),
            instrumentation_CUDA_preflight=dict(path=RNEW+'/CUDA_OBSERVER_PREFLIGHT.json',sha256=preflight['sha256']))
        derived=HERE/'DERIVED_EXECUTION_AUTHORIZATION_v2.json';c.write(derived,authorization)
        upload(derived,RNEW+'/DERIVED_EXECUTION_AUTHORIZATION_v2.json')
        command=[RPY,'-X','utf8','-B',RNEW+'/recovery_controller.py','--capsule',RROOT+'/capsule',
            '--freeze',RROOT+'/RESEARCH_FREEZE.json','--approval',RNEW+'/DERIVED_EXECUTION_AUTHORIZATION_v2.json',
            '--observer',RNEW+'/instrumented_sam_worker.py','--output',RNEW+'/CONTROLLER']
        c.write(HERE/'RECOVERY_PRE_LAUNCH.json',dict(command=command,derived_authorization_sha256=c.sha(derived),
            actual_preflight_sha256=preflight['sha256'],source_hashes=staging['source_hashes'],
            original_root_review_sha256=staging['root_review_sha256'],one_dispatch_only=True,
            no_rho0_rerun=True,remaining_updates=1000))
        raw=run(RPY+' -X utf8 -B -',f'''import json,os,subprocess,sys
from pathlib import Path
root=Path({RNEW!r});sys.path.insert(0,{RROOT+'/capsule'!r})
import runtime_common as c
assert c.sha(root/'DERIVED_EXECUTION_AUTHORIZATION_v2.json')=={c.sha(derived)!r}
assert not (root/'CONTROLLER').exists() and not (root/'NATIVE_LAUNCH.json').exists(), 'Never duplicate controller'
command={command!r}
c.write(root/'NATIVE_LAUNCH_PRE.json',dict(own_identity=c.own_identity(),command=command,
 approval_sha256=c.sha(root/'DERIVED_EXECUTION_AUTHORIZATION_v2.json'),source_hashes={staging['source_hashes']!r}))
env=dict(os.environ,PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',NUMEXPR_NUM_THREADS='2',VECLIB_MAXIMUM_THREADS='2')
with (root/'controller_stdout.log').open('xb') as out,(root/'controller_stderr.log').open('xb') as err:
 p=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=out,stderr=err,cwd={RROOT+'/capsule'!r},env=env,start_new_session=True)
receipt=dict(schema='unique_monitored_SAM_native_launch_v1',directly_created_controller_pid=p.pid,
 command=command,approval_sha256=c.sha(root/'DERIVED_EXECUTION_AUTHORIZATION_v2.json'),remaining_updates=1000,
 no_retry=True,no_rho0_rerun=True,own_identity_authority=str(root/'CONTROLLER/CONTROLLER_STARTED.json'))
c.write(root/'NATIVE_LAUNCH.json',receipt)
print(json.dumps(receipt))
''')
        receipt=json.loads(raw.decode('utf-8'));c.write(HERE/'RECOVERY_LAUNCH.json',receipt)
        print(json.dumps(dict(launched=True,pid=receipt['directly_created_controller_pid'],remote_root=RNEW,
                             actual_zero_update_CUDA_preflight_sha256=preflight['sha256'])))
    except BaseException as error:
        c.write(HERE/'RECOVERY_DISPATCH_FAILED_v2.json',dict(error=repr(error),no_retry=True,no_rho0_rerun=True,
            original_cause_unknown=True,source_hashes=staging['source_hashes'],remote_new_root=RNEW))
        raise

if __name__=='__main__':main()
