"""Root-owned once-only engineering launch; no scientific pipeline authority."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import shlex
import uuid
import zipfile

HERE=Path(__file__).resolve().parent
PRODUCTION=HERE.parent
TASK=PRODUCTION.parents[2]/'gpu_breakthrough_20261003'/'remote.py'
REMOTE_PY='/home/ubuntu/ai_gt_gpu_20261003_venv/bin/python'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p,s):
    assert sha(p)==s,'Actual metadata bytes'
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p,v):
    with Path(p).open('x',encoding='utf-8') as f:f.write(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n')

def main():
    a=argparse.ArgumentParser();a.add_argument('--assembly',required=True);a.add_argument('--assembly-sha',required=True)
    a.add_argument('--CPU-gate',required=True);a.add_argument('--CPU-gate-sha',required=True);args=a.parse_args()
    assembly=read(args.assembly,args.assembly_sha);cpu=read(args.CPU_gate,args.CPU_gate_sha)
    assert assembly['schema']=='feature_source_only_stage_capsule_assembly_v1'
    assert assembly['scientific_updates']==assembly['engineering_updates']==0
    assert cpu['schema']=='feature_stage_CPU_worker_CLI_gate_v1' and cpu['passed'] is True
    assert cpu['actual_research_updates']==0 and cpu['query_truth_read'] is False and cpu['GPU_context_initialized'] is False
    assert cpu['source_hashes']==assembly['source_hashes'],'Final source was actually tested'
    assert assembly['source_hashes']['feature_model.py']=='a6964a7dc4728b626ecb4dc4abbad6aef575d1e67b2cf559933545a052d53694'
    assert assembly['source_hashes']['stage_engine.py']=='aad4e0f3c449aaec842ac2ec87db98934f3b77c6898ae43fd094864f041e01d9'
    environment=PRODUCTION/'ENVIRONMENT_CONTRACT.json';env=read(environment,sha(environment))
    assert env['schema']=='feature_stage_environment_v1'
    token=uuid.uuid4().hex;local=HERE/('launch_'+token);local.mkdir()
    remote='/home/ubuntu/ai_gt_gpu_20261003/feature_contrastive_v1_engineering_'+token
    refs={s:assembly['stages']['repeat_f0_inner__'+s] for s in ('ssl','head')}
    runner=HERE/'engineering_runner.py'
    authority=dict(schema='feature_root_bounded_CUDA_engineering_admission_v1',
        engineering_execution_authorized=True,scientific_launch_authorized=False,max_actual_optimizer_updates=40,
        planned_optimizer_updates=28,planned_research_updates=0,source_hashes=assembly['source_hashes'],
        runner_source_sha256=sha(runner),runtime=env['runtime'],
        capsule_manifest_sha256_by_stage={s:r['manifest_sha256'] for s,r in refs.items()},
        actual_CPU_worker_CLI_gate=dict(path=str(Path(args.CPU_gate).resolve()),sha256=args.CPU_gate_sha),
        capsule_assembly=dict(path=str(Path(args.assembly).resolve()),sha256=args.assembly_sha),
        source_scope='Root personally read actual six-code stage design; finite engine compatibility only',
        coverage_limitations=['Actual FIT CUDA SSL is a short prefix, not6000 completion.',
            'Actual FIT CUDA heads here are scratch/random; learned-frozen transition CUDA data are explicit synthetic.',
            'This is not scientific fitting evidence, sustained throughput, or a live policy admission.'])
    auth=local/'AUTHORITY.json';write(auth,authority)
    archives={}
    for stage,ref in refs.items():
        root=Path(ref['path']);manifest=read(root/'CAPSULE.json',ref['manifest_sha256'])
        names=set(manifest['source_hashes'])|{'CAPSULE.json'}|{r['file'] for r in manifest['packets'].values()}
        assert {p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()}==names
        assert not any(p.is_symlink() for p in root.rglob('*'))
        archive=local/(stage+'.zip')
        with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED) as z:
            for name in sorted(names):z.write(root/name,name)
        archives[stage]=archive
    spec=importlib.util.spec_from_file_location('own_transport',TASK);transport=importlib.util.module_from_spec(spec);spec.loader.exec_module(transport)
    transport.run(REMOTE_PY+' -X utf8 -B -',script="from pathlib import Path\np=Path("+repr(remote)+"); assert not p.exists();p.mkdir();print('own engineering directory created')\n",timeout=30)
    for source,name in [(runner,'engineering_runner.py'),(auth,'AUTHORITY.json')]+[(p,s+'.zip') for s,p in archives.items()]:
        transport.upload(source,remote+'/'+name)
    payload=dict(root=remote,python=REMOTE_PY,authority_sha256=sha(auth),runner_sha256=sha(runner),
        capsule_manifest_sha256_by_stage=authority['capsule_manifest_sha256_by_stage'],
        archive_sha256={s:sha(p) for s,p in archives.items()})
    script='''import hashlib,json,os,subprocess,psutil,zipfile
from pathlib import Path
p=PAYLOAD
root=Path(p['root']);sha=lambda q:hashlib.sha256(Path(q).read_bytes()).hexdigest()
assert sha(root/'AUTHORITY.json')==p['authority_sha256'] and sha(root/'engineering_runner.py')==p['runner_sha256']
for stage in ('ssl','head'):
    archive=root/(stage+'.zip');assert sha(archive)==p['archive_sha256'][stage]
    target=root/stage;assert not target.exists();target.mkdir()
    with zipfile.ZipFile(archive) as z:
        assert all('/' not in n and '\\\\' not in n and n not in ('.','..') for n in z.namelist())
        z.extractall(target)
    assert sha(target/'CAPSULE.json')==p['capsule_manifest_sha256_by_stage'][stage]
env=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',NUMEXPR_NUM_THREADS='2',CUBLAS_WORKSPACE_CONFIG=':4096:8')
rows=[]
for mode,stage in [('ssl','ssl'),('head','head'),('synthetic','ssl')]:
    argv=[p['python'],'-X','utf8','-B',str(root/'engineering_runner.py'),'--authority',str(root/'AUTHORITY.json'),'--authority-sha',p['authority_sha256'],
        '--capsule',str(root/stage),'--capsule-sha',p['capsule_manifest_sha256_by_stage'][stage],'--mode',mode,'--output',str(root/('result_'+mode))]
    log=open(root/(mode+'.log'),'xb')
    child=subprocess.Popen(argv,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True,shell=False)
    own=psutil.Process(child.pid)
    identity=dict(pid=child.pid,create_time=own.create_time(),exe=own.exe(),cmdline=own.cmdline())
    rows.append(dict(mode=mode,stage=stage,argv=argv,identity=identity,output=str(root/('result_'+mode)),log=str(root/(mode+'.log'))))
receipt=dict(schema='feature_root_CUDA_engineering_native_launch_v1',remote_root=str(root),authority_sha256=p['authority_sha256'],source_sha256=p['runner_sha256'],
    scientific_updates=0,engineering_process_count=3,planned_updates=28,managed=rows)
with (root/'LAUNCH.json').open('x') as f:json.dump(receipt,f)
print(json.dumps(receipt))
'''.replace('PAYLOAD',repr(payload))
    raw=transport.run(REMOTE_PY+' -X utf8 -B -',script=script,timeout=45)
    receipt=json.loads(raw.decode('utf-8'));write(local/'LAUNCH.json',receipt)
    write(local/'LOCAL_DELIVERY.json',dict(local_root=str(local),remote_root=remote,authority_sha256=sha(auth),
        runner_sha256=sha(runner),launch_receipt_sha256=sha(local/'LAUNCH.json'),planned_engineering_updates=28,scientific_updates=0))
    print(json.dumps(dict(local_root=str(local),remote_root=remote,launch=str(local/'LAUNCH.json')),ensure_ascii=False))

if __name__=='__main__':main()
