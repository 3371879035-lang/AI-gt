"""One approved private source/legitimate FIT stage transfer; no launch or metric refs."""
from pathlib import Path,PurePosixPath
from datetime import datetime,timezone
import hashlib,json,zipfile,importlib.util
HERE=Path(__file__).resolve().parent
HELPER=Path(r'D:\AI+钢铁\research\gpu_breakthrough_20261003\remote.py')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p,v):
 assert not p.exists()
 p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
delivery=HERE/'scientific_freeze_v1/SCIENTIFIC_SOURCE_DELIVERY.json'
assert sha(delivery)=='507e4f750f997b7ad4d3f00cfce1eba7ddb2189d9bf9d606ac2100198e02408a'
plan=read(delivery);remote_root=PurePosixPath(plan['remote_root'])
assert str(remote_root)=='/home/ubuntu/ai_gt_gpu_20261003/feature_contrastive_v1_research_v1'
out=HERE/'source_staging_v1';assert not out.exists();out.mkdir()
expected={}
archive=out/'SOURCE_STAGE.zip'
with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
 for item in plan['remote_upload_plan']:
  local=Path(item['local']);target=PurePosixPath(item['remote']);assert sha(local)==item['sha256']
  assert local.is_file() and not local.is_symlink() and target.is_relative_to(remote_root)
  name=target.relative_to(remote_root).as_posix();assert name not in expected and '..' not in name.split('/')
  assert 'metric' not in name.lower() and 'truth' not in name.lower()
  expected[name]=item['sha256'];z.write(local,name)
assert len(expected)==57
intent=dict(schema='feature_approved_source_staging_intent_v1',at_utc=datetime.now(timezone.utc).isoformat(),
 remote_root=str(remote_root),archive_sha256=sha(archive),expected_files=expected,
 source_freeze_sha256=plan['source_freeze']['sha256'],source_delivery_sha256=sha(delivery),
 scientific_updates=0,launch_authorized=False,source_sha256=sha(__file__),task_helper_sha256=sha(HELPER))
write(out/'STAGING_INTENT.json',intent)
spec=importlib.util.spec_from_file_location('feature_own_remote_staging',HELPER);transport=importlib.util.module_from_spec(spec);spec.loader.exec_module(transport)
command='/home/ubuntu/ai_gt_gpu_20261003_venv/bin/python -X utf8 -B -'
create="""import json,os,psutil
from pathlib import Path
p=Path("""+repr(str(remote_root))+""")
assert p.parent==Path('/home/ubuntu/ai_gt_gpu_20261003') and p.parent.is_dir()
assert not p.exists(),'Existing scientific phase cannot be overwritten/reused'
p.mkdir(mode=0o700)
q=psutil.Process(os.getpid())
print(json.dumps(dict(created=str(p),identity=dict(pid=q.pid,create_time=q.create_time(),exe=q.exe(),cmdline=q.cmdline()),scientific_updates=0,native_launched=False)))
"""
try:
 created=json.loads(transport.run(command,create).decode('utf-8'))
 transport.upload(archive,str(remote_root/'SOURCE_STAGE.zip'))
 script="""import json,hashlib,zipfile,os,psutil
from pathlib import Path
p="""+repr(intent)+"""
root=Path(p['remote_root']);assert root.is_dir() and not root.is_symlink()
sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
archive=root/'SOURCE_STAGE.zip';assert sha(archive)==p['archive_sha256']
with zipfile.ZipFile(archive) as z:
 assert len(z.infolist())==len(p['expected_files']) and set(z.namelist())==set(p['expected_files'])
 for member in z.infolist():
  assert not member.is_dir() and not (member.external_attr>>16)&0o170000==0o120000
  dest=root/member.filename
  assert dest.resolve().is_relative_to(root.resolve()) and not dest.exists()
  raw=z.read(member);assert hashlib.sha256(raw).hexdigest()==p['expected_files'][member.filename]
  dest.parent.mkdir(parents=True,mode=0o700,exist_ok=True)
  with dest.open('xb') as f:f.write(raw)
for name,value in p['expected_files'].items():assert sha(root/name)==value
counts={}
for scope in ('repeat_f0_inner','repeat_f1_inner','repeat_f2_inner'):
 for stage in ('ssl','head'):
  capsule=root/'stage_capsules'/scope/stage
  manifest=json.loads((capsule/'CAPSULE.json').read_text())
  expected=set(manifest['source_hashes'])|{'CAPSULE.json'}|{v['file'] for v in manifest['packets'].values()}
  actual={str(q.relative_to(capsule)) for q in capsule.rglob('*') if q.is_file()}
  assert actual==expected and len(actual)==(8 if stage=='ssl' else 10)
  assert not any(q.is_symlink() for q in capsule.rglob('*'))
  assert set(manifest['packets'])==({'features'} if stage=='ssl' else {'features','targets','query'})
  counts[scope+'__'+stage]=len(actual)
assert sha(root/'FREEZE.json')==p['source_freeze_sha256']
q=psutil.Process(os.getpid())
receipt=dict(schema='feature_remote_source_staged_v1',passed=True,remote_root=str(root),all_file_hashes_exact=True,
 expected_files=p['expected_files'],stage_file_counts=counts,archive_sha256=p['archive_sha256'],
 source_freeze_sha256=p['source_freeze_sha256'],source_delivery_sha256=p['source_delivery_sha256'],
 identity=dict(pid=q.pid,create_time=q.create_time(),exe=q.exe(),cmdline=q.cmdline()),
 SSL_targets_and_query_features_physically_absent=True,query_truth_transferred=False,metric_bindings_transferred=False,
 scientific_updates=0,native_launched=False)
receipt_path=root/'SOURCE_STAGED.json'
with receipt_path.open('x') as f:json.dump(receipt,f,ensure_ascii=False,indent=2)
print(json.dumps(dict(receipt=receipt,remote_receipt=dict(path=str(receipt_path),sha256=sha(receipt_path)))))
"""
 verified=json.loads(transport.run(command,script).decode('utf-8'))
 receipt=dict(schema='feature_local_source_staging_receipt_v1',at_utc=datetime.now(timezone.utc).isoformat(),
  passed=True,staging_intent_sha256=sha(out/'STAGING_INTENT.json'),archive_sha256=sha(archive),
  actual_remote_create=created,actual_remote_verified=verified,scientific_updates=0,native_launched=False,
  task_helper_sha256=sha(HELPER),staging_source_sha256=sha(__file__))
 write(out/'STAGING_RECEIPT.json',receipt)
 print(json.dumps(dict(path=str(out/'STAGING_RECEIPT.json'),sha256=sha(out/'STAGING_RECEIPT.json'),
  remote_receipt=verified['remote_receipt']),ensure_ascii=False))
except BaseException as error:
 write(out/'STAGING_FAILED.json',dict(schema='feature_source_staging_failure_v1',
  error_type=type(error).__name__,error=str(error),scientific_updates=0,native_launched=False,
  automatic_retry=False,source_delivery_sha256=sha(delivery)))
 raise
