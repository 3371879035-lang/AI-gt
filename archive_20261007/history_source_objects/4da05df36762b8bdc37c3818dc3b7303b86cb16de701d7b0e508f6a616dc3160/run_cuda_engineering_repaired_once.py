"""Exactly one root-authorized engineering invocation, no research dispatch."""
from __future__ import annotations
import hashlib
import importlib.util
import json
from pathlib import Path
import shlex
import subprocess
import sys
from source.packet_contract import require,sha,write_new

HERE=Path(__file__).resolve().parent
AUTH=HERE/'ROOT_CUDA_ENGINEERING_AUTHORIZATION_v2.json'
AUTH_SHA='3d2fd08965406455fced16fd428e33f92aabf64b427dc01dcb5acbd9b71725a4'
REMOTE_ROOT='/home/ubuntu/ai_gt_gpu_20261003/model_dream_cycle_v2/engineering_cuda_v2'
REMOTE_PYTHON='/home/ubuntu/ai_gt_gpu_20261003_venv/bin/python'

def main():
    require(Path(sys.executable).resolve()==Path('D:/python/python.exe').resolve(),'Authorized Dpython')
    require(sha(AUTH)==AUTH_SHA,'Exact root authorization')
    auth=json.loads(AUTH.read_text(encoding='utf-8-sig'))
    require(auth['approved_by_root'] is True and auth['planned_actual_AdamW_updates']==9
            and auth['planned_backward_calls']==9 and auth['new_research_training_authorized'] is False,'Engineering only')
    capsule=Path(auth['prepared_capsule']['capsule'])
    require(sha(capsule/'CAPSULE.json')==auth['prepared_capsule']['manifest_sha256'],'Authorized capsule')
    manifest=json.loads((capsule/'CAPSULE.json').read_text(encoding='utf-8'))
    require(manifest['source_hashes']==auth['source_hashes'],'Authorized source set')
    inventory={p.relative_to(capsule).as_posix() for p in capsule.rglob('*') if p.is_file()}
    require(inventory==set(auth['source_hashes'])|{'CAPSULE.json','input_packet.pt'},'Exact truth-free source/packet inventory')
    for name,digest in auth['source_hashes'].items():require(sha(capsule/name)==digest,'Exact source bytes')
    require(sha(capsule/'input_packet.pt')==auth['prepared_capsule']['packet_sha256'],'Exact FIT packet')
    claim=HERE/'CUDA_ENGINEERING_ONCE_CLAIM_v2.json'
    write_new(claim,{'schema':'model_dream_unique_cuda_engineering_claim_v2','authorization_sha256':AUTH_SHA,
        'local_launcher_sha256':sha(__file__),'remote_root':REMOTE_ROOT,'planned_AdamW_updates':9,
        'planned_backward_calls':9,'research_updates':0,'automatic_retry':False})
    transport_path=HERE.parent/'remote.py'
    spec=importlib.util.spec_from_file_location('task_transport',transport_path)
    remote=importlib.util.module_from_spec(spec);spec.loader.exec_module(remote)
    create='from pathlib import Path\nimport json\np=Path('+repr(REMOTE_ROOT)+')\nassert not p.exists(),"Unique engineering directory already exists"\np.mkdir(parents=True,exist_ok=False)\n(p/"capsule"/"source").mkdir(parents=True)\nprint(json.dumps({"created":str(p)}))\n'
    remote.run(shlex.join([REMOTE_PYTHON,'-X','utf8','-B','-']),create,timeout=60)
    for name in sorted(inventory):remote.upload(capsule/name,REMOTE_ROOT+'/capsule/'+name)
    remote.upload(AUTH,REMOTE_ROOT+'/ROOT_AUTHORIZATION.json')
    payload={'root':REMOTE_ROOT,'python':REMOTE_PYTHON,'manifest_sha256':auth['prepared_capsule']['manifest_sha256'],
             'authorization_sha256':AUTH_SHA,'source_hashes':auth['source_hashes']}
    command='''import hashlib,json,subprocess,os
from pathlib import Path
p='''+repr(payload)+'''
sha=lambda q:hashlib.sha256(Path(q).read_bytes()).hexdigest()
root=Path(p['root']);cap=root/'capsule'
assert sha(root/'ROOT_AUTHORIZATION.json')==p['authorization_sha256']
assert sha(cap/'CAPSULE.json')==p['manifest_sha256']
for n,h in p['source_hashes'].items():assert sha(cap/n)==h
argv=[p['python'],'-X','utf8','-B',str(cap/'cuda_contract_gate.py'),'--capsule',str(cap),'--output',str(root/'CUDA_GATE.json'),'--execute-engineering-gate']
with (root/'LAUNCH_INTENT.json').open('x') as f:json.dump(dict(argv=argv,root_authorization_sha256=p['authorization_sha256'],planned_AdamW_updates=9,planned_backward_calls=9,research_updates=0),f)
env=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',NUMEXPR_NUM_THREADS='2',CUBLAS_WORKSPACE_CONFIG=':4096:8')
with (root/'gate.log').open('xb') as log:
    result=subprocess.run(argv,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,env=env,check=False)
files={q.name:sha(q) for q in root.iterdir() if q.is_file()}
print(json.dumps(dict(returncode=result.returncode,files=files,root=str(root))))
'''
    raw=remote.run(shlex.join([REMOTE_PYTHON,'-X','utf8','-B','-']),command,timeout=120)
    result=json.loads(raw.decode('utf-8'))
    write_new(HERE/'CUDA_ENGINEERING_REMOTE_EXECUTION_v2.json',result)
    destination=HERE/'cuda_engineering_receipts_v2';destination.mkdir(exist_ok=False)
    for name,digest in result['files'].items():
        require('/' not in name and name not in ('input_packet.pt',),'Only engineering receipts downloaded')
        subprocess.run(['scp',*remote.SSH_OPTIONS,remote.HOST+':'+REMOTE_ROOT+'/'+name,str(destination/name)],check=True,timeout=60)
        require(sha(destination/name)==digest,'Downloaded actual engineering receipt '+name)
    write_new(HERE/'CUDA_ENGINEERING_DOWNLOAD_BINDINGS_v2.json',{'schema':'model_dream_cuda_engineering_delivery_v2',
        'root_authorization_sha256':AUTH_SHA,'remote_execution_sha256':sha(HERE/'CUDA_ENGINEERING_REMOTE_EXECUTION_v2.json'),
        'files':{name:{'path':str(destination/name),'sha256':digest} for name,digest in result['files'].items()},
        'returncode':result['returncode'],'research_updates':0,'automatic_retry':False,'query_truth_transferred':False})
    if result['returncode']:raise SystemExit(result['returncode'])

if __name__=='__main__':main()
