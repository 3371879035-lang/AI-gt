"""Authorized source/capsule/gate staging only: no truth, model, GPU or launch."""
import hashlib
import importlib.util
import json
import shlex
import subprocess
import sys
import tarfile
from pathlib import Path

HERE=Path(__file__).resolve().parent
REMOTE='/home/ubuntu/ai_gt_gpu_20261003/model_dream_cycle_v1'
PYTHON='/home/ubuntu/ai_gt_gpu_20261003_venv/bin/python'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def write(path,value):
    with Path(path).open('x',encoding='utf-8') as file:json.dump(value,file,ensure_ascii=False,indent=2,allow_nan=False)

def main():
    assert str(Path(sys.executable).resolve()).lower()==r'd:\python\python.exe'
    assert sys.flags.utf8_mode and sys.flags.dont_write_bytecode
    remote_py=HERE.parent/'remote.py'
    spec=importlib.util.spec_from_file_location('own_staging_transport',remote_py)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    options,host=module.SSH_OPTIONS,module.HOST
    def rpc(source):
        result=subprocess.run(['ssh',*options,host,shlex.join([PYTHON,'-X','utf8','-B','-'])],
            input=source.encode('utf-8'),capture_output=True,timeout=60,shell=False)
        assert result.returncode==0,result.stderr.decode('utf-8','replace')[-5000:]
        return json.loads(result.stdout)
    root=HERE/'ROOT_NEW_SOURCE_LIVE_REVIEW_v1.json'
    assert sha(root)=='74f70b2f44864f901d82293b5b8a7b353619c5c767cdf5f4073063b036c0b6b3'
    review=json.loads(root.read_text(encoding='utf-8'))
    assert review['passed'] and review['live_research_launch_authorized']
    files={}
    capsule_inventories={}
    for scope,descriptor in review['capsules'].items():
        capsule=Path(descriptor['local_path']).resolve();assert capsule.is_relative_to(HERE)
        assert sha(capsule/'CAPSULE.json')==descriptor['manifest_sha256']
        manifest=json.loads((capsule/'CAPSULE.json').read_text(encoding='utf-8'))
        assert manifest['source_hashes']==review['worker_source_hashes']
        assert manifest['packet']['query_truth_physically_absent'] is True
        assert sha(capsule/'input_packet.pt')==descriptor['packet_sha256']==manifest['packet']['sha256']
        inventory={p.relative_to(capsule).as_posix():p for p in capsule.rglob('*') if p.is_file()}
        assert set(inventory)==set(review['worker_source_hashes'])|{'CAPSULE.json','input_packet.pt'}
        assert not any(p.is_symlink() for p in capsule.rglob('*'))
        for name,digest in review['worker_source_hashes'].items():assert sha(inventory[name])==digest
        capsule_inventories['capsules_v3/'+scope]={name:sha(path) for name,path in inventory.items()}
        for name,path in inventory.items():files['capsules_v3/'+scope+'/'+name]=path
    gate_refs={
        'ROOT_NEW_SOURCE_LIVE_REVIEW_v1.json':(root,sha(root)),
        'CUDA_GATE_v3.json':(HERE/'cuda_engineering_receipts_v2/CUDA_GATE.json','3d8d2f8c080cb649bbf9a56005f40d8ce9be865a94e19c2f6c78eeab1d8673cf'),
        'ROOT_DEPLOYMENT_GATE_v1.json':(HERE/'ROOT_DEPLOYMENT_GATE_v1.json','40a3698c62723cc92ffd38391bac62c24eecb91d202d59b1109b796ee30bdee4')}
    for name,(path,digest) in gate_refs.items():
        assert sha(path)==digest
        assert json.loads(path.read_text(encoding='utf-8'))['passed'] is True
        files['gates/'+name]=path
    stage=HERE/'native_staging_v1';stage.mkdir(exist_ok=False)
    archive=stage/'CAPSULES_GATES_v3.tar'
    with tarfile.open(archive,'w') as bundle:
        for name,path in sorted(files.items()):bundle.add(path,arcname=name,recursive=False)
    archive_sha=sha(archive)
    manifest={'schema':'model_dream_native_staging_manifest_v1','remote_root':REMOTE,
        'files':{name:sha(path) for name,path in sorted(files.items())},
        'capsule_inventories':capsule_inventories,'archive_sha256':archive_sha,
        'controller_source_hashes':review['controller_source_hashes'],
        'worker_source_hashes':review['worker_source_hashes'],'query_truth_or_METRIC_BINDINGS_uploaded':False,
        'actual_research_dispatch':False}
    write(stage/'STAGING_MANIFEST.json',manifest)
    remote_archive=REMOTE+'/staging_v1/CAPSULES_GATES_v3.tar'
    payload={'root':REMOTE,'archive':remote_archive,'expected_archive_sha256':archive_sha}
    pre=rpc('''import hashlib,json
from pathlib import Path
p='''+repr(payload)+'''
root=Path(p['root']);assert root.is_absolute() and root.name=='model_dream_cycle_v1'
for name in ['staging_v1','jobs','results','gates','launches']:(root/name).mkdir(parents=True,exist_ok=True)
archive=Path(p['archive']);exists=archive.exists()
if exists:assert hashlib.sha256(archive.read_bytes()).hexdigest()==p['expected_archive_sha256'],'Existing archive differs; preserve and reconcile'
print(json.dumps(dict(existing_archive_verified=exists)))
''')
    if not pre['existing_archive_verified']:
        result=subprocess.run(['scp',*options,str(archive),host+':'+remote_archive],capture_output=True,timeout=60,shell=False)
        assert result.returncode==0,result.stderr.decode('utf-8','replace')[-5000:]
    payload.update(manifest=manifest)
    receipt=rpc('''import hashlib,json,tarfile
from pathlib import Path
p='''+repr(payload)+'''
root=Path(p['root']);archive=Path(p['archive']);sha=lambda path:hashlib.sha256(Path(path).read_bytes()).hexdigest()
assert sha(archive)==p['expected_archive_sha256']
with tarfile.open(archive,'r') as bundle:
    members=bundle.getmembers();assert {m.name for m in members}==set(p['manifest']['files'])
    assert len(members)==len(p['manifest']['files']) and all(m.isfile() for m in members)
    for member in members:
        target=root/member.name;assert target.resolve().is_relative_to(root.resolve()) and '..' not in Path(member.name).parts
        target.parent.mkdir(parents=True,exist_ok=True)
        raw=bundle.extractfile(member).read();expected=p['manifest']['files'][member.name]
        assert hashlib.sha256(raw).hexdigest()==expected
        if target.exists():assert sha(target)==expected,'Existing frozen file differs'
        else:
            with target.open('xb') as f:f.write(raw)
for name,expected in p['manifest']['files'].items():assert sha(root/name)==expected
for directory,inventory in p['manifest']['capsule_inventories'].items():
    capsule=root/directory;assert not capsule.is_symlink()
    actual={x.relative_to(capsule).as_posix():sha(x) for x in capsule.rglob('*') if x.is_file()}
    assert actual==inventory and not any(x.is_symlink() for x in capsule.rglob('*'))
receipt=dict(schema='model_dream_remote_source_staged_receipt_v1',passed=True,remote_root=str(root),archive_sha256=sha(archive),files=p['manifest']['files'],capsule_exact_inventories=True,query_truth_or_METRIC_BINDINGS_uploaded=False,actual_research_dispatch=False,actual_GPU_context_created=False)
path=root/'staging_v1/STAGED_CAPSULES_AND_GATES_v3.json'
with path.open('x') as f:json.dump(receipt,f,ensure_ascii=False,indent=2)
print(json.dumps(dict(receipt=receipt,remote_receipt_path=str(path),remote_receipt_sha256=sha(path))))
''')
    receipt.update(local_archive_sha256=archive_sha,local_manifest_sha256=sha(stage/'STAGING_MANIFEST.json'),
        staging_program_sha256=sha(__file__),task_transport_sha256=sha(remote_py))
    write(stage/'REMOTE_STAGING_RECEIPT.json',receipt)
    print(json.dumps({'path':str(stage/'REMOTE_STAGING_RECEIPT.json'),'sha256':sha(stage/'REMOTE_STAGING_RECEIPT.json'),
        'remote_receipt_sha256':receipt['remote_receipt_sha256'],'remote_root':REMOTE,
        'actual_research_dispatch':False,'query_truth_or_METRIC_BINDINGS_uploaded':False},ensure_ascii=False))

if __name__=='__main__':main()
