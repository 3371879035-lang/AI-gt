"""Dedicated new-phase native transport. No call occurs at construction.

Uses the existing task SSH key/known-host options through pinned remote.py.
Only recorded own PIDs are queried; there is no process enumeration, kill,
retry, model import, target load, or competition operation in this module.
"""
from __future__ import annotations
import base64
import importlib.util
import json
import shlex
import subprocess
from pathlib import Path, PurePosixPath
from control_schema import require, digest, file_sha, hash64, validate_study

HERE = Path(__file__).resolve().parent
TASK_REMOTE = HERE.parents[2] / 'gpu_breakthrough_20261003' / 'remote.py'
CODE_FILES = {'feature_model.py', 'stage_engine.py', 'packet_contract.py',
              'research_worker.py', 'saved_audit.py', 'control_schema.py'}


def own_launch_source(payload):
    """Argv/ownership native helper shared with the bounded local native test."""
    return '''import hashlib,json,os,subprocess,psutil,time
from pathlib import Path
p=''' + repr(payload) + '''
sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
assert sha(p['freeze_path'])==p['freeze_sha256'],'Actual external FREEZE bytes changed'
assert sha(p['input_path'])==p['input_sha256'],'Actual intent/request bytes changed'
if p.get('capsule_manifest'):
    root=Path(p['capsule_manifest']).parent
    assert sha(p['capsule_manifest'])==p['capsule_manifest_sha256']
    manifest=json.loads(Path(p['capsule_manifest']).read_text())
    assert manifest['schema']=='feature_stage_capsule_v1'
    assert manifest['scope']==p['scope'] and manifest['stage']==p['stage']
    assert manifest['simulation_only'] is False
    code={'feature_model.py','stage_engine.py','packet_contract.py','research_worker.py','saved_audit.py','control_schema.py'}
    assert set(manifest['source_hashes'])==code
    packetkeys={'features'} if p['stage']=='ssl' else {'features','targets','query'}
    assert set(manifest['packets'])==packetkeys
    declared=code|{'CAPSULE.json'}|{r['file'] for r in manifest['packets'].values()}
    actual={str(f.relative_to(root)) for f in root.rglob('*') if f.is_file()}
    assert actual==declared and not any(f.is_symlink() for f in root.rglob('*')),'Physical closed capsule inventory'
    for name,value in manifest['source_hashes'].items():assert sha(root/name)==value
    for value in manifest['packets'].values():assert sha(root/value['file'])==value['sha256']
out=Path(p['output']);assert not out.exists(),'Completed/pending output is never relaunched'
launch=Path(p['launch_dir']);launch.mkdir(parents=True,exist_ok=False)
with (launch/'LAUNCH_INTENT.json').open('x') as f:json.dump(p,f,ensure_ascii=False)
log=open(launch/'stdout.log','ab')
env=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',CUBLAS_WORKSPACE_CONFIG=':4096:8')
child=subprocess.Popen(p['argv'],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True,shell=False)
with (launch/'CHILD_CREATED.json').open('x') as f:json.dump(dict(pid=child.pid,expected_argv=p['argv'],input_sha256=p['input_sha256']),f)
identity=None
end=time.monotonic()+3
while time.monotonic()<end:
    try:
        q=psutil.Process(child.pid)
        candidate=dict(pid=q.pid,create_time=q.create_time(),exe=q.exe(),cmdline=q.cmdline())
        if candidate['cmdline']==p['argv']:identity=candidate;break
    except psutil.NoSuchProcess:raise RuntimeError('Own child ended before exact identity; preserve intent, no retry')
    except psutil.Error:pass
    time.sleep(.02)
assert identity is not None,'Unknown own launch identity; no execution claim'
receipt=dict(schema='feature_native_own_launch_receipt_v1',simulation_only=False,
    process_identity=identity,argv=p['argv'],input_sha256=p['input_sha256'],
    freeze_sha256=p['freeze_sha256'],kind=p['kind'],output=str(out),launch_dir=str(launch),
    DRIVER_path=str(launch/'DRIVER.json'),intent_sha256=p['intent_sha256'],actually_launched=True)
with (launch/'DRIVER.json').open('x') as f:json.dump(receipt,f,ensure_ascii=False)
print(json.dumps(receipt))
'''


def own_status_source(managed):
    """Short circuit creation/exe mismatches before ever reading a reused PID's argv."""
    return '''import hashlib,json,psutil
from pathlib import Path
rows={}
for item in ''' + repr(managed) + ''':
    row={};out=Path(item['output'])
    refs={'result':out/'RESULT.json','failed':out/'FAILED.json'} if item['kind']=='worker' else {'audit':out,'failed':out.with_name(out.name+'.FAILED.json')}
    for name,p in refs.items():
        if p.is_file():
            raw=p.read_bytes();row[name]=dict(path=str(p),sha256=hashlib.sha256(raw).hexdigest())
    ident=item['process_identity']
    try:
        q=psutil.Process(ident['pid'])
        if q.create_time()!=ident['create_time']:row.update(alive=False,identity_status='PID_reused')
        elif q.exe()!=ident['exe']:row.update(alive=False,identity_status='own_executable_mismatch')
        elif q.cmdline()!=ident['cmdline']:row.update(alive=False,identity_status='own_argv_mismatch')
        else:row.update(alive=q.is_running() and q.status()!=psutil.STATUS_ZOMBIE,identity_status='own_identity_exact')
    except psutil.NoSuchProcess:row.update(alive=False,identity_status='confirmed_absent')
    except psutil.Error as error:row.update(alive=None,identity_status='unknown',identity_error=type(error).__name__)
    rows[item['id']]=row
print(json.dumps(rows))
'''


class NativeTransport:
    def __init__(self, settings, contract, local_mirror, fixture_runner=None):
        self.contract = validate_study(contract)
        self.settings = dict(settings)
        self.simulation_only = contract['simulation_only']
        require((fixture_runner is not None) == self.simulation_only, 'Live transport/fixture separation')
        self.fixture_runner = fixture_runner
        self.local_mirror = Path(local_mirror).resolve()
        self.remote_root = PurePosixPath(settings['remote_root'])
        require(self.remote_root.is_absolute() and '..' not in self.remote_root.parts
                and self.remote_root.name.startswith('feature_contrastive_v1'), 'Dedicated new-phase remote root')
        require(file_sha(TASK_REMOTE) == settings['task_transport_sha256'], 'Pinned existing task SSH source changed')
        spec = importlib.util.spec_from_file_location('feature_dedicated_task_remote', TASK_REMOTE)
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        self.options, self.host = list(module.SSH_OPTIONS), module.HOST
        self._within(settings['remote_freeze'])
        require(PurePosixPath(settings['remote_python']).is_absolute(), 'Pinned absolute Python runtime')
        require(settings['device'] in ('cpu', 'cuda:0'), 'Only admitted device')

    def _within(self, path):
        p=PurePosixPath(str(path))
        require(p.is_absolute() and '..' not in p.parts and p.is_relative_to(self.remote_root), 'Remote path escaped own new phase')
        return str(p)

    def local_path(self, remote_path):
        remote=PurePosixPath(self._within(remote_path))
        p=(self.local_mirror / Path(*remote.relative_to(self.remote_root).parts)).resolve()
        require(p.is_relative_to(self.local_mirror), 'Local mirror escape')
        return p

    def _python(self, source, timeout=60):
        if self.simulation_only:
            return self.fixture_runner(source)
        argv=['ssh',*self.options,self.host,shlex.join([self.settings['remote_python'],'-X','utf8','-B','-'])]
        r=subprocess.run(argv,input=source.replace('\r\n','\n').encode('utf-8'),capture_output=True,timeout=timeout,shell=False)
        require(r.returncode==0, 'Own SSH operation failed; no retry: '+r.stderr.decode('utf-8','replace')[-4000:])
        return json.loads(r.stdout.decode('utf-8'))

    def write_remote_once(self, remote_path, payload):
        path=self._within(remote_path)
        raw=(json.dumps(payload,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode('utf-8')
        encoded=base64.b64encode(raw).decode('ascii')
        return self._python('''import base64,hashlib,json
from pathlib import Path
p=Path('''+repr(path)+''');raw=base64.b64decode('''+repr(encoded)+''')
p.parent.mkdir(parents=True,exist_ok=True)
if p.exists():assert p.read_bytes()==raw,'Existing metadata preserved; content mismatch'
else:
    with p.open('xb') as f:f.write(raw)
print(json.dumps(dict(path=str(p),sha256=hashlib.sha256(raw).hexdigest())))
''')

    def worker_argv(self, intent, remote_intent, intent_file_sha):
        capsule=self._within(intent['capsule']['path'])
        return [self.settings['remote_python'],'-X','utf8','-B',capsule+'/research_worker.py',
            '--intent',self._within(remote_intent),'--intent-sha',intent_file_sha,
            '--freeze',self.settings['remote_freeze'],'--freeze-sha',intent['study_binding']['freeze_sha256'],
            '--device',self.settings['device']]

    def launch_worker(self, intent):
        require(intent['simulation_only'] == self.simulation_only, 'Launch fixture/live mismatch')
        require(intent['study_binding'] == self.contract['study_binding'], 'Worker actual freeze/source binding')
        token=digest(intent)
        input_ref=self.write_remote_once(str(self.remote_root/'intents'/(token+'.json')),intent)
        payload=dict(kind='worker',argv=self.worker_argv(intent,input_ref['path'],input_ref['sha256']),
            freeze_path=self.settings['remote_freeze'],freeze_sha256=self.contract['study_binding']['freeze_sha256'],
            input_path=input_ref['path'],input_sha256=input_ref['sha256'],intent_sha256=token,
            output=self._within(intent['output_dir']),launch_dir=self._within(str(self.remote_root/'launches'/('worker_'+token))),
            capsule_manifest=self._within(intent['capsule']['path']+'/CAPSULE.json'),
            capsule_manifest_sha256=intent['capsule']['manifest_sha256'],scope=intent['scope'],stage=intent['stage'])
        return self._python(own_launch_source(payload))

    def launch_audit(self, intent, worker_receipt_ref):
        token=digest(intent)
        remote_intent=self._within(str(self.remote_root/'intents'/(token+'.json')))
        intent_ref=self.write_remote_once(remote_intent,intent)
        output=self._within(str(self.remote_root/'audits'/token/'AUDIT.json'))
        request=dict(schema='feature_stage_saved_audit_request_v1',intent=intent_ref,
            worker_receipt=dict(path=self._within(worker_receipt_ref['path']),sha256=worker_receipt_ref['sha256']),output=output)
        ref=self.write_remote_once(str(self.remote_root/'audit_requests'/(token+'.json')),request)
        capsule=self._within(intent['capsule']['path'])
        argv=[self.settings['remote_python'],'-X','utf8','-B',capsule+'/saved_audit.py',
            '--request',ref['path'],'--request-sha',ref['sha256'],
            '--freeze',self.settings['remote_freeze'],'--freeze-sha',self.contract['study_binding']['freeze_sha256'],
            '--device',self.settings['device']]
        payload=dict(kind='audit',argv=argv,freeze_path=self.settings['remote_freeze'],
            freeze_sha256=self.contract['study_binding']['freeze_sha256'],input_path=ref['path'],input_sha256=ref['sha256'],
            intent_sha256=token,output=output,launch_dir=self._within(str(self.remote_root/'launches'/('audit_'+token))),
            capsule_manifest=capsule+'/CAPSULE.json',capsule_manifest_sha256=intent['capsule']['manifest_sha256'],
            scope=intent['scope'],stage=intent['stage'])
        return self._python(own_launch_source(payload))

    def statuses(self, managed):
        rows=[]
        for key,value in managed.items():
            rows.append(dict(id=key,kind=value['kind'],output=self._within(value['output']),process_identity=value['process_identity']))
        return self._python(own_status_source(rows)) if rows else {}

    def aggregate_resources(self):
        return self._python('''import json,psutil,subprocess
v=psutil.virtual_memory();r=dict(cpu_percent=psutil.cpu_percent(interval=.2),free_RAM_bytes=v.available,total_RAM_bytes=v.total)
p=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.total','--format=csv,noheader,nounits','-i','0'],capture_output=True,text=True,shell=False)
r['GPU_aggregate_csv']=p.stdout.strip() if p.returncode==0 else None
print(json.dumps(r))
''')

    def fetch(self, remote_path, expected_sha):
        remote=self._within(remote_path); local=self.local_path(remote)
        require(hash64(expected_sha), 'Expected artifact hash')
        if local.exists():
            require(file_sha(local)==expected_sha, 'Existing fetched artifact changed; no overwrite')
            return local
        local.parent.mkdir(parents=True,exist_ok=True)
        pending=local.with_name(local.name+'.FETCH_PENDING')
        require(not pending.exists(), 'Interrupted download preserved; explicit reconcile required')
        require(not self.simulation_only, 'Fixture fetch needs pre-created labelled local mirror files')
        r=subprocess.run(['scp',*self.options,self.host+':'+remote,str(pending)],capture_output=True,timeout=60,shell=False)
        require(r.returncode==0 and file_sha(pending)==expected_sha, 'Fetched bytes invalid; pending evidence preserved')
        pending.replace(local)
        return local

    def raw_json(self, ref):
        path=self.fetch(ref['path'],ref['sha256'])
        return path,json.loads(path.read_text(encoding='utf-8-sig'))

    def fetch_worker_artifacts(self, result):
        refs=[result['terminal_checkpoint']]
        if result.get('prediction'):refs.append(result['prediction'])
        for point in result.get('checkpoint_records',[]):
            # Actual production references use {path,sha256}; metadata scalars
            # are never treated as paths or rewritten in original receipts.
            for value in point.values():
                if isinstance(value,dict) and 'path' in value and 'sha256' in value:
                    refs.append(value)
        seen=set()
        for ref in refs:
            if (ref['path'],ref['sha256']) not in seen:
                self.fetch(ref['path'],ref['sha256']);seen.add((ref['path'],ref['sha256']))
        return len(seen)

    def fetch_admission_artifacts(self, result):
        """Required local gate bytes plus small curve files, no intermediate states.

        Remote freshprocess audit still verifies every saved model/FIT decode;
        transferring all intermediate .pt files is not a scheduling dependency.
        """
        refs=[result['terminal_checkpoint']]
        if result.get('prediction'):refs.append(result['prediction'])
        for point in result.get('checkpoint_records',[]):
            for name in ('statistics','prediction'):
                ref=point.get(name)
                if ref:refs.append(ref)
        seen=set()
        for ref in refs:
            pair=(ref['path'],ref['sha256'])
            if pair not in seen:
                self.fetch(*pair);seen.add(pair)
        return len(seen)
