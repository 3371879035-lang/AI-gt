from pathlib import Path
import json,hashlib,subprocess,time,tarfile
import deploy as d
ROOT=d.ROOT/'architecture_learning';REMOTE=d.REMOTE+'/architecture_learning'
serial=str(time.time_ns());obs=ROOT/'observations';obs.mkdir(exist_ok=True)
script='''from pathlib import Path
import tarfile,hashlib,json,subprocess
p=Path(REMOTE);out=p/'continuation_collected.tar.gz';files=[]
with tarfile.open(out,'w:gz') as z:
 for sec in ['continuation','continuation_source']:
  for f in (p/sec).rglob('*'):
   if f.is_file() and not f.is_symlink(): z.add(f,arcname=f.relative_to(p).as_posix());files.append(f.relative_to(p).as_posix())
print(json.dumps({'files':files,'sha256':hashlib.sha256(out.read_bytes()).hexdigest(),'bytes':out.stat().st_size}))
'''.replace('REMOTE',repr(REMOTE))
raw=d.call(script);info=json.loads(raw.decode());local=obs/(serial+'_continuation.tar.gz')
subprocess.run(['scp',*d.remote.SSH_OPTIONS,d.remote.HOST+':'+REMOTE+'/continuation_collected.tar.gz',str(local)],check=True)
assert d.sha(local)==info['sha256'];
with tarfile.open(local) as z:
 for m in z.getmembers():
  assert m.isfile() and not m.name.startswith('/') and '..' not in Path(m.name).parts
 z.extractall(ROOT/'remote_results')
print(json.dumps({'archive':str(local),'sha256':d.sha(local),'bytes':local.stat().st_size,'files':len(info['files'])}))
