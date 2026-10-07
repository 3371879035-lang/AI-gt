"""Own one approved full-FIT job and two fresh saved decoders, without retries.

Only the seven closed capsule files, final freeze and root review are uploaded.
Process identities are recorded by each process itself. Status reads job files,
never enumerates processes or operates on any other PID.
"""
import argparse
import base64
import hashlib
import importlib.util
import json
from pathlib import Path, PurePosixPath
import shlex
import subprocess
import sys

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
REMOTE_ROOT = '/home/ubuntu/ai_gt_gpu_20261003/model_dream_cycle_v1/diagnostic_time_mini_v1'
REMOTE_PYTHON = '/home/ubuntu/ai_gt_gpu_20261003_venv/bin/python'
FREEZE_SHA = '28c66a9598b1c91aaec08eaee71924c0a8404aa96a53700fbe898da4433905e3'
TRANSPORT_SHA = '65031b1cdadfdf43fbee092c83b20cbef3579c490bbe9ff6f37b9b4562804bf2'
OUTPUT = REMOTE_ROOT+'/fullfit_2000'

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def require(ok,message):
    if not ok: raise AssertionError(message)
def read(path): return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def write_new(path,value):
    with Path(path).open('x',encoding='utf-8',newline='\n') as stream:
        stream.write(json.dumps(value,ensure_ascii=False,indent=2)+'\n')

def setup():
    require(Path(sys.executable).resolve() == Path('D:/python/python.exe').resolve()
            and sys.flags.utf8_mode and sys.flags.dont_write_bytecode, 'Dpython UTF8/-B only')
    freeze_path = HERE/'FULLFIT_FREEZE.json'
    require(sha(freeze_path) == FREEZE_SHA, 'Exact separately approved freeze')
    freeze = read(freeze_path)
    require(freeze['status'] == 'valid' and freeze['fullfit_authorized'] is True
            and freeze['target_steps'] == 2000, 'Exactly one authorized fullfit2000')
    review = freeze['root_review']
    require(sha(review['local_path']) == review['sha256'], 'Actual root admission bytes')
    approval = read(review['local_path'])
    require(approval['passed'] is True and approval['fullfit_launch_authorized'] is True
            and approval['maximum_fullfit_runs'] == 1 and approval['target_steps'] == 2000
            and approval['source_hashes'] == freeze['source_hashes']
            and approval['packet_sha256'] == freeze['packet_sha256'], 'Root single-run scope')
    for name,digest in freeze['source_hashes'].items():
        require(sha(HERE/'capsule'/name) == digest, 'Closed immutable capsule '+name)
    require(sha(HERE/'capsule/CAPSULE.json') == freeze['capsule_manifest_sha256']
            and sha(HERE/'capsule/input_packet.pt') == freeze['packet_sha256'], 'Packet manifest exact')
    remote_source = STUDY.parent/'remote.py'
    require(sha(remote_source) == TRANSPORT_SHA, 'Previously bound dedicated transport')
    spec = importlib.util.spec_from_file_location('diagnostic_own_task_remote',remote_source)
    transport = importlib.util.module_from_spec(spec);spec.loader.exec_module(transport)
    return freeze,transport

def remote(transport,source,timeout=60):
    command = shlex.join([REMOTE_PYTHON,'-X','utf8','-B','-'])
    result = subprocess.run(['ssh',*transport.SSH_OPTIONS,transport.HOST,command],
        input=source.replace('\r\n','\n').encode('utf-8'),capture_output=True,timeout=timeout,shell=False)
    require(result.returncode == 0,'Remote operation preserved failure: '+result.stderr.decode('utf-8','replace')[-6000:])
    return json.loads(result.stdout.decode('utf-8'))

def upload(transport,local,target):
    require(PurePosixPath(target).is_relative_to(PurePosixPath(REMOTE_ROOT)), 'Dedicated diagnostic remote path')
    subprocess.run(['scp',*transport.SSH_OPTIONS,str(local),transport.HOST+':'+target],
                   capture_output=True,check=True,timeout=60,shell=False)

def fetch(transport,target,local,digest):
    require(PurePosixPath(target).is_relative_to(PurePosixPath(REMOTE_ROOT)), 'Own artifact only')
    local = Path(local)
    require(local.resolve().is_relative_to(HERE), 'Own local artifact only')
    if local.exists():
        require(sha(local) == digest, 'Existing download is immutable');return
    local.parent.mkdir(parents=True,exist_ok=True)
    subprocess.run(['scp',*transport.SSH_OPTIONS,transport.HOST+':'+target,str(local)],
                   capture_output=True,check=True,timeout=60,shell=False)
    require(sha(local) == digest, 'Actual downloaded bytes exact')

def stage_launch(freeze,transport):
    receipt_path = HERE/'FULLFIT_LAUNCH_RECEIPT.json'
    require(not receipt_path.exists(), 'No second launch or restart')
    files = {REMOTE_ROOT+'/capsule/'+name:HERE/'capsule'/name for name in freeze['source_hashes']}
    files.update({REMOTE_ROOT+'/capsule/CAPSULE.json':HERE/'capsule/CAPSULE.json',
        REMOTE_ROOT+'/capsule/input_packet.pt':HERE/'capsule/input_packet.pt',
        REMOTE_ROOT+'/FULLFIT_FREEZE.json':HERE/'FULLFIT_FREEZE.json',
        REMOTE_ROOT+'/ROOT_FULLFIT_SOURCE_REVIEW.json':Path(freeze['root_review']['local_path'])})
    require(len(files) == 9, 'Only truth-free seven-file capsule and two approval metadata files')
    digests = {target:sha(local) for target,local in files.items()}
    staging = remote(transport,"""import json
from pathlib import Path
p=Path("""+repr(REMOTE_ROOT)+""")
assert not p.exists(),'Existing diagnostic staging preserved; no automatic retry'
p.mkdir(parents=True,exist_ok=False)
(p/'capsule/source').mkdir(parents=True,exist_ok=False)
print(json.dumps({'new_root':str(p),'training_started':False}))
""")
    for target,local in files.items():upload(transport,local,target)
    payload = {'root':REMOTE_ROOT,'freeze_sha256':FREEZE_SHA,'files':digests,
        'argv':[REMOTE_PYTHON,'-X','utf8','-B',REMOTE_ROOT+'/capsule/fullfit_worker.py',
            '--capsule',REMOTE_ROOT+'/capsule','--freeze',REMOTE_ROOT+'/FULLFIT_FREEZE.json',
            '--freeze-sha',FREEZE_SHA,'--output',OUTPUT],
        'output':OUTPUT,'orchestrator_source_sha256':sha(__file__)}
    receipt = remote(transport,"""import hashlib,json,os,subprocess,sys,time
from pathlib import Path
p="""+repr(payload)+"""
sha=lambda q:hashlib.sha256(Path(q).read_bytes()).hexdigest()
for name,digest in p['files'].items():assert sha(name)==digest,'Uploaded bytes mismatch '+name
assert sha(Path(p['root'])/'FULLFIT_FREEZE.json')==p['freeze_sha256']
f=json.loads((Path(p['root'])/'FULLFIT_FREEZE.json').read_text())
assert f['status']=='valid' and f['fullfit_authorized'] is True and f['target_steps']==2000
assert f['source_hashes']==json.loads((Path(p['root'])/'capsule/CAPSULE.json').read_text())['source_hashes']
review=f['root_review'];assert sha(review['path'])==review['sha256']
approval=json.loads(Path(review['path']).read_text());assert approval['fullfit_launch_authorized'] is True and approval['maximum_fullfit_runs']==1
out=Path(p['output']);assert not out.exists(),'Worker owns one absent output directory'
launch=Path(p['root'])/'launch';launch.mkdir(exist_ok=False)
fields=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()
own=dict(pid=os.getpid(),create_time=time.time()-time.clock_gettime(time.CLOCK_BOOTTIME)+int(fields[19])/os.sysconf('SC_CLK_TCK'),exe=str(Path(sys.executable).resolve()),argv=list(getattr(sys,'orig_argv',sys.argv)))
intent=dict(schema='diagnostic_single_fullfit_launch_intent_v1',source_freeze_sha256=p['freeze_sha256'],planned_AdamW_updates=2000,argv=p['argv'],orchestrator_source_sha256=p['orchestrator_source_sha256'],launcher_own_identity=own,automatic_retry=False)
with (launch/'LAUNCH_INTENT.json').open('x') as s:json.dump(intent,s,ensure_ascii=False)
log=(launch/'stdout.log').open('xb')
env=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',NUMEXPR_NUM_THREADS='2',CUBLAS_WORKSPACE_CONFIG=':4096:8')
child=subprocess.Popen(p['argv'],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True,shell=False)
receipt=dict(intent,actually_launched=True,child_PID_returned_by_own_Popen=child.pid,worker_self_identity_path=str(out/'IDENTITY.json'),remote_output=str(out),staged_file_sha256=p['files'],identity_handshake_pending=True,other_PID_inspection=False,automatic_competition_upload=False)
with (launch/'LAUNCH_RECEIPT.json').open('x') as s:json.dump(receipt,s,ensure_ascii=False)
print(json.dumps(receipt))
""")
    receipt['local_prior_staging'] = staging
    write_new(receipt_path,receipt)
    print(json.dumps({'launch_receipt':str(receipt_path),'sha256':sha(receipt_path),'actual_training_launches':1,'automatic_retry':False}))

def status(transport):
    return remote(transport,"""import base64,hashlib,json
from pathlib import Path
root=Path("""+repr(OUTPUT)+""");value={}
for name in ['IDENTITY.json','RESULT.json','FAILED.json']:
 q=root/name
 if q.exists():
  raw=q.read_bytes();value[name]={'data':json.loads(raw),'sha256':hashlib.sha256(raw).hexdigest(),'bytes_base64':base64.b64encode(raw).decode()}
print(json.dumps(value))
""")

def download(transport):
    current = status(transport)
    require('FAILED.json' not in current and 'RESULT.json' in current, 'Complete result required; no restart on failure')
    entry = current['RESULT.json'];result = entry['data']
    require(result['status'] == 'complete' and result['completed_steps'] == result['AdamW_steps_this_process']
            == result['backward_calls_this_process'] == 2000 and result['source_freeze_sha256'] == FREEZE_SHA, 'Actual fixed2000 receipt')
    folder = HERE/'fullfit_artifacts';folder.mkdir(exist_ok=True)
    for name in ('IDENTITY.json','RESULT.json'):
        entry = current[name];q = folder/name
        if q.exists():require(sha(q) == entry['sha256'], 'Existing result metadata exact')
        else:q.write_bytes(base64.b64decode(entry['bytes_base64']))
        require(sha(q) == entry['sha256'], 'Received metadata bytes exact')
    for record in result['checkpoint_records']:
        for key in ('checkpoint','prediction'):
            require(PurePosixPath(record[key]).parent == PurePosixPath(OUTPUT), 'Only own worker artifact')
            fetch(transport,record[key],folder/PurePosixPath(record[key]).name,record[key+'_sha256'])
    print(json.dumps({'result':str(folder/'RESULT.json'),'sha256':sha(folder/'RESULT.json'),
        'actual_AdamW_updates':result['AdamW_steps_this_process'],'actual_backward_calls':result['backward_calls_this_process'],
        'elapsed_seconds':result['elapsed_seconds'],'max_allocated_cuda_bytes':result['max_allocated_cuda_bytes']}))

def audit(transport,index):
    require(index in (1,2), 'Exactly two fresh saved decoder processes')
    result_path = HERE/'fullfit_artifacts/RESULT.json';result_sha = sha(result_path)
    request = {'schema':'diagnostic_time_mini_saved_decoder_request_v1','result':OUTPUT+'/RESULT.json',
        'result_sha256':result_sha,'output':REMOTE_ROOT+'/decoder_'+str(index)+'_AUDIT.json'}
    request_path = REMOTE_ROOT+'/decoder_'+str(index)+'_REQUEST.json'
    argv = [REMOTE_PYTHON,'-X','utf8','-B',REMOTE_ROOT+'/capsule/fullfit_worker.py',
        '--capsule',REMOTE_ROOT+'/capsule','--freeze',REMOTE_ROOT+'/FULLFIT_FREEZE.json',
        '--freeze-sha',FREEZE_SHA,'--audit-request',request_path]
    payload = {'request':request,'request_path':request_path,'argv':argv,'freeze_sha256':FREEZE_SHA}
    metadata = remote(transport,"""import hashlib,json,subprocess
from pathlib import Path
p="""+repr(payload)+"""
request=Path(p['request_path']);out=Path(p['request']['output'])
assert not request.exists() and not out.exists(),'Existing decoder run preserved; no retry'
with request.open('x') as stream:json.dump(p['request'],stream,ensure_ascii=False)
r=subprocess.run(p['argv'],stdin=subprocess.DEVNULL,capture_output=True,timeout=45,shell=False)
if r.returncode:
 with request.with_suffix('.FAILED.json').open('x') as stream:json.dump({'status':'invalid_execution_preserved','returncode':r.returncode,'stderr':r.stderr.decode('utf-8','replace'),'automatic_retry':False},stream)
 raise RuntimeError(r.stderr.decode('utf-8','replace')[-6000:])
raw=out.read_bytes();a=json.loads(raw)
assert a['passed'] is True and a['actual_AdamW_updates']==a['actual_backward_calls']==0
print(json.dumps({'output':str(out),'sha256':hashlib.sha256(raw).hexdigest(),'audit':a}))
""",timeout=60)
    target = HERE/'fullfit_artifacts'/('decoder_'+str(index)+'_AUDIT.json')
    fetch(transport,metadata['output'],target,metadata['sha256'])
    print(json.dumps({'audit':str(target),'sha256':sha(target),'actual_AdamW_updates':0,'actual_backward_calls':0,'passed':True}))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('operation',choices=['stage-launch','status','download','audit'])
    parser.add_argument('--audit-index',type=int)
    args = parser.parse_args();freeze,transport = setup()
    if args.operation == 'stage-launch':stage_launch(freeze,transport)
    elif args.operation == 'status':
        current = status(transport)
        print(json.dumps({name:{'sha256':entry['sha256'],'data':entry['data']} for name,entry in current.items()}))
    elif args.operation == 'download':download(transport)
    else:audit(transport,args.audit_index)

if __name__ == '__main__':main()
