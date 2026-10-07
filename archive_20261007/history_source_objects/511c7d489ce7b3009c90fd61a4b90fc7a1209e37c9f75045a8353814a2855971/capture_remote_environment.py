"""Capture one actual read-only task SSH environment response locally."""
from pathlib import Path
import sys,subprocess,json,hashlib,datetime,time
HERE=Path(__file__).resolve().parent
REMOTE=Path(r'D:\AI+钢铁\research\gpu_breakthrough_20261003\remote.py')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
script=HERE/'inspect_remote_environment.py'
out=HERE/'ACTUAL_REMOTE_ENVIRONMENT.json'
if out.exists():raise RuntimeError('Existing environment evidence is immutable')
argv=[sys.executable,'-X','utf8','-B',str(REMOTE),'--command',
 '/home/ubuntu/ai_gt_gpu_20261003_venv/bin/python -X utf8 -B -','--script',str(script),'--timeout','120']
start=time.perf_counter();r=subprocess.run(argv,capture_output=True,text=True,encoding='utf-8')
receipt=dict(schema='feature_remote_environment_capture_v1',at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
 command=argv,remote_helper_sha256=sha(REMOTE),inspect_source_sha256=sha(script),returncode=r.returncode,
 elapsed_seconds=time.perf_counter()-start,stdout=r.stdout,stderr=r.stderr,optimizer_updates=0,backward_calls=0)
if r.returncode!=0:
 p=HERE/'ACTUAL_REMOTE_ENVIRONMENT_FAILED.json';p.write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');raise SystemExit(r.returncode)
actual=json.loads(r.stdout)
if actual['optimizer_updates']!=0 or actual['backward_calls']!=0:raise RuntimeError('Read-only result changed')
receipt['actual']=actual
out.write_text(json.dumps(receipt,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
print(json.dumps(dict(path=str(out),sha256=sha(out),actual=actual),ensure_ascii=False))
