"""Consume exact root execution authorization once; preserve native identities."""
import hashlib
import importlib.util
import json
import shlex
import subprocess
import sys
import time
from pathlib import Path
import psutil

HERE=Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(path,value):
    with Path(path).open('x',encoding='utf-8') as file:json.dump(value,file,ensure_ascii=False,indent=2,allow_nan=False)

def main():
    assert str(Path(sys.executable).resolve()).lower()==r'd:\python\python.exe'
    assert sys.flags.utf8_mode and sys.flags.dont_write_bytecode
    authorization=HERE/'ROOT_FREEZE_EXECUTION_AUTHORIZATION_v3.json'
    assert sha(authorization)=='fa92140ccb7593b5b3145cb3874b43611bff3fbbbcd30c89d0443c828a5a4923'
    auth=json.loads(authorization.read_text(encoding='utf-8'))
    assert auth['schema']=='root_frozen_model_dream_execution_authorization_v1' and auth['approved_by_root'] is True
    freeze_path=Path(auth['freeze_path']).resolve();assert freeze_path.is_relative_to(HERE)
    assert sha(freeze_path)==auth['freeze_sha256']
    freeze=json.loads(freeze_path.read_text(encoding='utf-8'))
    metric=Path(auth['metric_bindings_path']).resolve();assert metric.is_relative_to(HERE)
    assert sha(metric)==auth['metric_bindings_sha256']==freeze['local_metric_bindings_sha256']
    runtime=Path(auth['runtime']).resolve();assert runtime==HERE/'live_runtime_v3' and not runtime.exists()
    for name,digest in auth['controller_source_hashes'].items():assert sha(HERE/name)==digest
    for name,digest in auth['worker_source_hashes'].items():assert sha(HERE/name)==digest
    stage=auth['remote_staging_receipt'];assert sha(stage['path'])==stage['sha256']
    transport=HERE.parent/'remote.py';assert sha(transport)==freeze['transport']['task_transport_sha256']
    spec=importlib.util.spec_from_file_location('own_native_controller_transport',transport)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    remote=freeze['transport']['remote_freeze'];python=freeze['transport']['remote_python']
    payload={'path':remote,'root':freeze['transport']['remote_root'],'sha256':auth['freeze_sha256']}
    def rpc(source):
        result=subprocess.run(['ssh',*module.SSH_OPTIONS,module.HOST,shlex.join([python,'-X','utf8','-B','-'])],
            input=source.encode('utf-8'),capture_output=True,timeout=60,shell=False)
        assert result.returncode==0,result.stderr.decode('utf-8','replace')[-5000:]
        return json.loads(result.stdout)
    pre=rpc('''import json
from pathlib import Path
p='''+repr(payload)+'''
target=Path(p['path']);root=Path(p['root']);assert target.is_relative_to(root)
assert not target.exists(),'Exact FREEZE upload authorized once; existing destination preserved'
assert (root/'jobs').is_dir() and (root/'results').is_dir()
print(json.dumps(dict(remote_FREEZE_absent=True)))
''')
    assert pre['remote_FREEZE_absent']
    launch_dir=HERE/'native_controller_launch_v3';launch_dir.mkdir(exist_ok=False)
    write(launch_dir/'FREEZE_UPLOAD_INTENT.json',{'root_authorization_sha256':sha(authorization),
        'local_FREEZE_path':str(freeze_path),'remote_FREEZE_path':remote,'freeze_sha256':auth['freeze_sha256'],
        'METRIC_BINDINGS_uploaded':False})
    result=subprocess.run(['scp',*module.SSH_OPTIONS,str(freeze_path),module.HOST+':'+remote],
        capture_output=True,timeout=60,shell=False)
    assert result.returncode==0,result.stderr.decode('utf-8','replace')[-5000:]
    verified=rpc('''import hashlib,json
from pathlib import Path
p='''+repr(payload)+'''
actual=hashlib.sha256(Path(p['path']).read_bytes()).hexdigest();assert actual==p['sha256']
print(json.dumps(dict(remote_FREEZE_path=p['path'],remote_FREEZE_sha256=actual,query_truth_uploaded=False)))
''')
    write(launch_dir/'FREEZE_UPLOAD_RECEIPT.json',verified)
    argv=[str(Path(sys.executable)),'-X','utf8','-B',str(HERE/'policy_controller.py'),
        '--freeze',str(freeze_path),'--metric-bindings',str(metric),'--runtime',str(runtime),'--live']
    argv_sha=hashlib.sha256(json.dumps(argv,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()
    write(launch_dir/'LOCAL_NATIVE_LAUNCH_INTENT.json',{'argv':argv,'argv_sha256':argv_sha,
        'root_authorization_sha256':sha(authorization),'freeze_sha256':sha(freeze_path),
        'runtime':str(runtime),'automatic_retry':False})
    log=(launch_dir/'controller.log').open('ab')
    child=subprocess.Popen(argv,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
        cwd=str(HERE),shell=False,creationflags=subprocess.CREATE_NO_WINDOW|subprocess.CREATE_NEW_PROCESS_GROUP)
    write(launch_dir/'CHILD_CREATED.json',{'pid':child.pid,'expected_argv':argv,'identity_handshake_pending':True,
        'freeze_sha256':sha(freeze_path),'root_authorization_sha256':sha(authorization)})
    identity=None;deadline=time.monotonic()+5
    while time.monotonic()<deadline:
        try:
            process=psutil.Process(child.pid)
            candidate={'pid':process.pid,'created':process.create_time(),'exe':process.exe(),'cmdline':process.cmdline()}
            if candidate['cmdline']==argv:identity=candidate;break
        except psutil.NoSuchProcess:raise RuntimeError('Local controller ended before identity handshake; no automatic retry')
        except psutil.Error:pass
        time.sleep(.02)
    assert identity is not None,'Controller identity unresolved; preserve own child and intent'
    receipt={'schema':'model_dream_actual_native_controller_launch_receipt_v3','actually_launched':True,
        'local_controller_identity':identity,'argv':argv,'argv_sha256':argv_sha,'runtime':str(runtime),
        'root_authorization_sha256':sha(authorization),'freeze_sha256':sha(freeze_path),
        'controller_source_hashes':auth['controller_source_hashes'],'FREEZE_upload_receipt':verified,
        'simulation_only':False,'remote_research_workers_launch_count_not_yet_observed':True,
        'query_truth_or_METRIC_BINDINGS_uploaded':False,'automatic_retry':False}
    path=launch_dir/'LOCAL_NATIVE_LAUNCH_RECEIPT.json';write(path,receipt)
    print(json.dumps({'path':str(path),'sha256':sha(path),'identity':identity,'runtime':str(runtime),
        'actual_local_controller_launched':True,'remote_launch_count_pending_first_consumed_state':True},ensure_ascii=False))

if __name__=='__main__':main()
