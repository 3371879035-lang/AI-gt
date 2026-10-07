from pathlib import Path
import json,time,hashlib,contextlib,io
import deploy as d
ROOT=d.ROOT/'architecture_learning';REMOTE=d.REMOTE+'/architecture_learning'
script='''from pathlib import Path
import psutil,json,subprocess,hashlib,time
p=Path(REMOTE);states=[];receipts={}
for f in (p/'launches').glob('*.json'):
 r=json.loads(f.read_text());s={'mode':r['mode'],'arm':r['arm'],'run_id':r['run_id'],'pid':r['pid'],'same_identity_alive':False}
 try:
  v=psutil.Process(r['pid'])
  if abs(v.create_time()-r['created'])<.01:s['same_identity_alive']=v.exe()==r['exe'] and v.cmdline()==r['cmdline'] and v.status()!=psutil.STATUS_ZOMBIE
 except psutil.NoSuchProcess:pass
 states.append(s)
for f in (p/'engineering/cuda_alpha').rglob('*.json'):
 receipts[f.relative_to(p).as_posix()]={'sha256':hashlib.sha256(f.read_bytes()).hexdigest(),'value':json.loads(f.read_text())}
for section in ['runs','continuation','extraction_continued','research_actor/pt_stability']:
 for f in (p/section).rglob('*.json'):
  if f.name in ('LATEST.json','STATE.json','COMPLETED.json','AUDIT_COMPLETED.json','FAILED.json','AUDIT_FAILED.json','SUSPENDED.json') or f.name.endswith('_FAILED.json'):
   receipts[f.relative_to(p).as_posix()]={'sha256':hashlib.sha256(f.read_bytes()).hexdigest(),'value':json.loads(f.read_text())}
g=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.total,power.draw','--format=csv,noheader,nounits'],capture_output=True,text=True)
print(json.dumps({'states':states,'receipts':receipts,'GPU_aggregate':g.stdout.strip(),'CPU_aggregate':psutil.cpu_percent(.1),'freeRAM':psutil.virtual_memory().available,'time':time.time()}))
'''.replace('REMOTE',repr(REMOTE))
with contextlib.redirect_stdout(io.StringIO()): raw=d.call(script)
result=json.loads(raw.decode('utf-8'))
out=ROOT/'observations'/f'{time.time_ns()}_live.json';out.write_bytes(raw)
for rel,receipt in result['receipts'].items():
 if rel.startswith('engineering/cuda_alpha/'):
  p=ROOT/'remote_results'/rel;p.parent.mkdir(parents=True,exist_ok=True)
  # Retain exact bytes via a second pinned read rather than JSON reserialization.
  with contextlib.redirect_stdout(io.StringIO()):
   b=d.call('import sys\nfrom pathlib import Path\nsys.stdout.buffer.write(Path('+repr(REMOTE+'/'+rel)+').read_bytes())\n')
  assert hashlib.sha256(b).hexdigest()==receipt['sha256'];p.write_bytes(b)
print(json.dumps({'snapshot':str(out),'states':result['states'],'GPU':result['GPU_aggregate'],'receipts':{k:{'pass':v['value'].get('pass'),'status':v['value'].get('status'),'points':len(v['value'].get('points',[]))} for k,v in result['receipts'].items()}}))
