from pathlib import Path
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
