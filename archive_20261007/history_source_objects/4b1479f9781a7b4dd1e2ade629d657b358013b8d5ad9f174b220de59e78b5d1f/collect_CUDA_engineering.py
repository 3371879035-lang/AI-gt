"""One bounded own-driver observation; no relaunch or process list."""
from pathlib import Path
from datetime import datetime,timezone
import importlib.util,json,hashlib,contextlib,io
BASE=Path(__file__).resolve().parent
helper=Path(r'D:\AI+钢铁\research\gpu_breakthrough_20261003\remote.py')
assert hashlib.sha256(helper.read_bytes()).hexdigest()=='65031b1cdadfdf43fbee092c83b20cbef3579c490bbe9ff6f37b9b4562804bf2'
spec=importlib.util.spec_from_file_location('own_transport',helper);remote=importlib.util.module_from_spec(spec);spec.loader.exec_module(remote)
script='''from pathlib import Path
import json,hashlib,psutil
root=Path('/home/ubuntu/ai_gt_gpu_20261003/warm_adaptation_engineering_root_v1')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
p=root/'ENGINEERING_DRIVER.json';identity=json.loads(p.read_text());assert identity['pid']==67282
alive=False
try:
 process=psutil.Process(identity['pid'])
 alive=abs(process.create_time()-identity['create_time'])<.01 and process.exe()==identity['executable'] and process.cmdline()==identity['argv'] and process.status()!=psutil.STATUS_ZOMBIE
except psutil.NoSuchProcess:pass
out=root/'actual_cuda_engineering_attempt_v2';result=out/'CUDA_ENGINEERING_RESULT.json';failed=out/'CUDA_ENGINEERING_FAILED.json'
files={}
for name in ('CUDA_ENGINEERING_RESULT.json','CUDA_ENGINEERING_FAILED.json','ENGINEERING_BUDGET.jsonl'):
 p=out/name
 if p.exists():files[name]={'path':str(p),'sha256':sha(p),'text':p.read_text('utf8')}
data={'identity':identity,'identity_sha256':sha(root/'ENGINEERING_DRIVER.json'),'alive_exact_identity':alive,
 'completed':result.exists(),'failed':failed.exists(),'files':files,
 'own_stderr_tail':(root/'engineering_v2.stderr').read_text('utf8')[-16000:],
 'own_log_tail':(root/'engineering_v2.log').read_text('utf8')[-4000:]}
print(json.dumps(data))
'''
with contextlib.redirect_stdout(io.StringIO()):
    raw=remote.run('/home/ubuntu/ai_gt_gpu_20261003_venv/bin/python -X utf8 -B -',script=script,timeout=30)
v=json.loads(raw.decode('utf8'));stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')
out=BASE/('CUDA_OBSERVATION_'+stamp+'.json');out.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
print(json.dumps({'observation':str(out),'sha256':hashlib.sha256(out.read_bytes()).hexdigest(),
 'alive':v['alive_exact_identity'],'completed':v['completed'],'failed':v['failed'],
 'stderr_tail':v['own_stderr_tail'][-2000:]},ensure_ascii=False))
