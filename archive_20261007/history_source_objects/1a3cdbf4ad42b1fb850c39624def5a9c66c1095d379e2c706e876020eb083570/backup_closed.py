"""Archive only this task's closed remote project; NAS copied after each segment."""
from pathlib import Path
import argparse, json, subprocess, time
import deploy as d

LOCAL=d.ROOT/'session_recovery'
REMOTE='/home/ubuntu/ai_gt_gpu_recovery_20261004'
PROJECT='/home/ubuntu/ai_gt_gpu_20261003'
WORKER=r'''from pathlib import Path
import hashlib,json,os,psutil,sys,tarfile,time,traceback
p=Path('/home/ubuntu/ai_gt_gpu_recovery_20261004');p.mkdir(exist_ok=True)
v=psutil.Process(os.getpid());identity={'pid':v.pid,'created':v.create_time(),'exe':v.exe(),'cmdline':v.cmdline(),'created_unix':time.time()}
(p/'DRIVER.json').write_text(json.dumps(identity,indent=2))
try:
 base=Path('/home/ubuntu/ai_gt_gpu_20261003');files=[]
 for f in sorted(base.rglob('*')):
  if not f.is_file() or f.is_symlink() or 'architecture_learning' in f.relative_to(base).parts or '__pycache__' in f.parts:continue
  files.append(f)
 manifest=[]
 with tarfile.open(p/'closed_project.tar.gz.part','w:gz',compresslevel=3) as z:
  for f in files:
   rel=f.relative_to(base).as_posix();h=hashlib.sha256()
   with f.open('rb') as handle:
    for block in iter(lambda:handle.read(1024*1024),b''):h.update(block)
   stat=f.stat();manifest.append({'path':rel,'size':stat.st_size,'sha256':h.hexdigest()});z.add(f,arcname=rel,recursive=False)
  (p/'MANIFEST.json').write_text(json.dumps({'schema':'closed_project_recovery_v1','remote_project':str(base),'files':manifest,'NAS_excluded_active_separately_collected':True,'created_unix':time.time()},indent=2))
  z.add(p/'MANIFEST.json',arcname='_RECOVERY_MANIFEST.json',recursive=False)
 (p/'closed_project.tar.gz.part').rename(p/'closed_project.tar.gz')
 h=hashlib.sha256()
 with (p/'closed_project.tar.gz').open('rb') as handle:
  for block in iter(lambda:handle.read(1024*1024),b''):h.update(block)
 (p/'COMPLETED.json').write_text(json.dumps({'status':'ARCHIVE_READY','files':len(manifest),'source_bytes':sum(x['size'] for x in manifest),'archive_bytes':(p/'closed_project.tar.gz').stat().st_size,'archive_sha256':h.hexdigest(),'scientific_reaudit':False,'created_unix':time.time()},indent=2))
except Exception:
 (p/'FAILED.json').write_text(traceback.format_exc());raise
'''
def launch():
    LOCAL.mkdir(exist_ok=True)
    receipt=LOCAL/'BACKUP_LAUNCH.json';assert not receipt.exists(),'Never duplicate closed backup'
    source=LOCAL/'backup_worker.py';source.write_text(WORKER,encoding='utf-8')
    d.call('from pathlib import Path\np=Path('+repr(REMOTE)+')\nassert not p.exists()\np.mkdir()\n')
    d.remote.upload(source,REMOTE+'/backup_worker.py')
    raw=d.call('import subprocess,json,psutil,time\nfrom pathlib import Path\np=Path('+repr(REMOTE)+')\nlog=open(p/"backup.log","wb")\nc=subprocess.Popen(['+repr(d.PY)+',"-X","utf8","-B",str(p/"backup_worker.py")],cwd=p,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)\nv=psutil.Process(c.pid)\nr={"pid":v.pid,"created":v.create_time(),"exe":v.exe(),"cmdline":v.cmdline(),"time":time.time()}\n(p/"LAUNCH.json").write_text(json.dumps(r,indent=2))\nprint(json.dumps(r))\n')
    receipt.write_bytes(raw)
def poll():
    raw=d.call('from pathlib import Path\nimport json,psutil\np=Path('+repr(REMOTE)+')\nr=json.loads((p/"LAUNCH.json").read_text());alive=False\ntry:\n v=psutil.Process(r["pid"])\n if abs(v.create_time()-r["created"])<.01:alive=v.exe()==r["exe"] and v.cmdline()==r["cmdline"] and v.status()!=psutil.STATUS_ZOMBIE\nexcept psutil.NoSuchProcess:pass\nprint(json.dumps({"same_identity_alive":alive,"completed":json.loads((p/"COMPLETED.json").read_text()) if (p/"COMPLETED.json").exists() else None,"failed":(p/"FAILED.json").read_text() if (p/"FAILED.json").exists() else None}))\n')
    (LOCAL/'LATEST.json').write_bytes(raw)
def collect():
    poll();latest=d.read(LOCAL/'LATEST.json');assert latest['completed'] and not latest['failed']
    target=LOCAL/'closed_project.tar.gz';assert not target.exists(),'Do not repeat completed large transfer'
    subprocess.run(['scp',*d.remote.SSH_OPTIONS,d.remote.HOST+':'+REMOTE+'/closed_project.tar.gz',str(target)],check=True)
    assert d.sha(target)==latest['completed']['archive_sha256']
    d.write(LOCAL/'LOCAL_ARCHIVE_VERIFIED.json',{'archive':str(target),'sha256':d.sha(target),'bytes':target.stat().st_size,'status':'all_closed_remote_files_recovered_as_archive','time':time.time(),'scientific_reaudit':False})
    print(json.dumps({'archive':str(target),'bytes':target.stat().st_size,'sha256_exact':True}))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['launch','poll','collect']);a=p.parse_args();globals()[a.mode]()
