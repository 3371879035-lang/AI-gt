"""Warm-stage native transport definitions. Construction makes no SSH call.

Only a new source-bound runtime admission enables live methods. No process
enumeration, termination, automatic retry, training import or truth transfer.
All output directories belong to their worker/audit, not the launcher.
"""
from __future__ import annotations

import base64
import importlib.util
import json
import shlex
import subprocess
from pathlib import Path, PurePosixPath

import control_schema as s


def own_launch_source(payload):
    """Future driver checks only its own newly created child identity."""
    return '''import hashlib,json,os,subprocess,time,psutil
from pathlib import Path
p='''+repr(payload)+'''
sha=lambda x:hashlib.sha256(Path(x).read_bytes()).hexdigest()
digest=lambda x:hashlib.sha256(json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
assert sha(p['freeze_path'])==p['freeze_sha256']
assert sha(p['input_path'])==p['input_sha256']
cap=Path(p['capsule_manifest']).parent
assert not cap.is_symlink() and not any(x.is_symlink() for x in cap.rglob('*'))
assert sha(p['capsule_manifest'])==p['capsule_manifest_sha256']
m=json.loads(Path(p['capsule_manifest']).read_text('utf-8-sig'))
assert m['schema']=='warm_adaptation_capsule_v1' and m['kind']==p['capsule_kind'] and m['scope']==p['scope']
code={'feature_model.py','adaptation_engine.py','packet_contract.py','research_worker.py','saved_audit.py','control_schema.py'}
inputs={'features.pt','targets.pt','PARENT.pt','PARENT_RESULT.json','PARENT_AUDIT.json'}
if p['capsule_kind']=='audit':inputs.update({'query.pt','PARENT_QUERY_PREDICTION.npz'})
assert set(m['source_hashes'])==code and set(m['files'])==inputs
assert {x.relative_to(cap).as_posix() for x in cap.rglob('*') if x.is_file()}==code|inputs|{'CAPSULE.json'}
assert digest(m['source_hashes'])==p['source_bundle_sha256']
for n,h in m['source_hashes'].items():assert sha(cap/n)==h
for n,h in m['files'].items():assert sha(cap/n)==h
out=Path(p['output_dir']);assert not out.exists(),'No pending/completed output is relaunched'
launch=Path(p['launch_dir']);launch.mkdir(parents=True,exist_ok=False)
with (launch/'LAUNCH_INTENT.json').open('x',encoding='utf-8') as f:json.dump(p,f,ensure_ascii=False)
env=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',NUMEXPR_NUM_THREADS='2',CUBLAS_WORKSPACE_CONFIG=':4096:8')
log=open(launch/'stdout.log','ab')
child=subprocess.Popen(p['argv'],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True,shell=False)
with (launch/'CHILD_CREATED.json').open('x',encoding='utf-8') as f:json.dump(dict(pid=child.pid,expected_argv=p['argv']),f)
identity=None;end=time.monotonic()+3
while time.monotonic()<end:
 try:
  q=psutil.Process(child.pid);argv=q.cmdline()
  if argv==p['argv']:
   identity=dict(pid=q.pid,create_time=q.create_time(),executable=q.exe(),argv=argv,argv_sha256=digest(argv));break
 except psutil.NoSuchProcess:raise RuntimeError('Own child exited before exact identity; no retry')
 except psutil.Error:pass
 time.sleep(.02)
assert identity is not None,'Own identity unknown; no retry'
r=dict(schema='warm_native_launch_receipt_v1',simulation_only=False,launch_accepted=True,actually_launched=True,
 intent_sha256=p['intent_sha256'],kind=p['kind'],identity=identity,argv=p['argv'],input_sha256=p['input_sha256'],
 freeze_sha256=p['freeze_sha256'],output_dir=p['output_dir'],launch_dir=str(launch))
with (launch/'DRIVER.json').open('x',encoding='utf-8') as f:json.dump(r,f,ensure_ascii=False)
print(json.dumps(r))
'''


def own_status_source(managed):
    """Never enumerate processes; never inspect argv after PID reuse."""
    return '''import hashlib,json,psutil
from pathlib import Path
rows={}
for item in '''+repr(managed)+''':
 row={};out=Path(item['output_dir'])
 targets={'result':out/'RESULT.json','failed':out/'FAILED.json'} if item['kind']=='worker' else {'audit':out/'AUDIT.json','failed':out/'AUDIT.json.FAILED.json'}
 for name,p in targets.items():
  if p.is_file():row[name]=dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
 identity=item['identity']
 try:
  q=psutil.Process(identity['pid'])
  if q.create_time()!=identity['create_time']:row.update(alive=False,identity_status='PID_reused')
  elif q.exe()!=identity['executable']:row.update(alive=False,identity_status='own_executable_mismatch')
  elif q.cmdline()!=identity['argv']:row.update(alive=False,identity_status='own_argv_mismatch')
  else:row.update(alive=q.is_running() and q.status()!=psutil.STATUS_ZOMBIE,identity_status='own_identity_exact')
 except psutil.NoSuchProcess:row.update(alive=False,identity_status='confirmed_absent')
 except psutil.Error as error:row.update(alive=None,identity_status='unknown',identity_error=type(error).__name__)
 rows[item['id']]=row
print(json.dumps(rows))
'''


class NativeTransport:
    def __init__(self, settings, contract, mirror, fixture_runner=None):
        s.closed(settings, {'remote_root','remote_python','remote_freeze','task_remote','device'}, 'native transport settings')
        self.settings=dict(settings);self.contract=contract;self.mirror=mirror
        self.simulation_only=contract['simulation_only'];self.fixture_runner=fixture_runner
        s.require((fixture_runner is not None)==self.simulation_only, 'Fixture/live native boundary')
        self.remote_root=PurePosixPath(settings['remote_root'])
        s.require(self.remote_root.is_absolute() and '..' not in self.remote_root.parts
            and ('warm_adaptation' in self.remote_root.name or 'followup_model_proposal_v1' in self.remote_root.name), 'Only new warm phase root')
        s.require(PurePosixPath(settings['remote_python']).is_absolute() and settings['device']=='cuda:0', 'Pinned native Python/device')
        self._within(settings['remote_freeze'])
        s.ref(settings['task_remote'],'pinned task transport',True)
        self.options=None;self.host=None
        if not self.simulation_only:
            spec=importlib.util.spec_from_file_location('warm_pinned_task_remote',settings['task_remote']['path'])
            module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
            self.options=list(module.SSH_OPTIONS);self.host=module.HOST

    def _within(self,path):
        p=PurePosixPath(str(path))
        s.require(p.is_absolute() and '..' not in p.parts and p.is_relative_to(self.remote_root),'Remote path outside own warm phase')
        return str(p)

    def _python(self,source):
        if self.simulation_only:return self.fixture_runner(source)
        argv=['ssh',*self.options,self.host,shlex.join([self.settings['remote_python'],'-X','utf8','-B','-'])]
        result=subprocess.run(argv,input=source.replace('\r\n','\n').encode('utf-8'),capture_output=True,timeout=60,shell=False)
        s.require(result.returncode==0,'Own native operation failed; preserved/no retry: '+result.stderr.decode('utf-8','replace')[-2000:])
        return json.loads(result.stdout.decode('utf-8'))

    def write_remote_once(self,path,value):
        path=self._within(path);raw=(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode('utf-8')
        encoded=base64.b64encode(raw).decode('ascii')
        return self._python('''import base64,hashlib,json
from pathlib import Path
p=Path('''+repr(path)+''');raw=base64.b64decode('''+repr(encoded)+''')
p.parent.mkdir(parents=True,exist_ok=True)
if p.exists():assert p.read_bytes()==raw,'No overwrite of prior metadata'
else:
 with p.open('xb') as f:f.write(raw)
print(json.dumps(dict(path=str(p),sha256=hashlib.sha256(raw).hexdigest())))
''')

    def worker_argv(self,intent,intent_ref):
        cap=self._within(intent['stage_capsule']['path'])
        return [self.settings['remote_python'],'-X','utf8','-B',cap+'/research_worker.py',
            '--intent-json',self._within(intent_ref['path']),'--intent-sha256',intent_ref['sha256'],
            '--freeze',self.settings['remote_freeze'],'--freeze-sha256',intent['study_binding']['freeze_sha256']]

    def _payload(self,kind,intent,input_ref,argv,output_dir):
        token=s.digest(intent);descriptor=intent['stage_capsule'] if kind=='worker' else intent['audit_capsule']
        capsule=self._within(descriptor['path'])
        return {'kind':kind,'argv':argv,'freeze_path':self.settings['remote_freeze'],
            'freeze_sha256':intent['study_binding']['freeze_sha256'],'input_path':self._within(input_ref['path']),
            'input_sha256':input_ref['sha256'],'intent_sha256':token,'output_dir':self._within(output_dir),
            'launch_dir':str(self.remote_root/'launches'/(kind+'_'+token)),
            'capsule_manifest':capsule+'/CAPSULE.json','capsule_manifest_sha256':descriptor['manifest_sha256'],
            'capsule_kind':'training' if kind=='worker' else 'audit','scope':intent['scope'],
            'source_bundle_sha256':intent['study_binding']['source_bundle_sha256']}

    def launch_worker(self,intent):
        s.validate_intent(intent,self.contract)
        token=s.digest(intent)
        intent_ref=self.write_remote_once(str(self.remote_root/'intents'/(token+'.json')),intent)
        return self._python(own_launch_source(self._payload('worker',intent,intent_ref,
            self.worker_argv(intent,intent_ref),intent['output_dir'])))

    def launch_audit(self,intent,result_ref):
        s.validate_intent(intent,self.contract);s.ref(result_ref,'worker result')
        token=s.digest(intent);intent_ref=self.write_remote_once(str(self.remote_root/'intents'/(token+'.json')),intent)
        output=str(PurePosixPath(self.contract['runtime_output_root'])/'saved_audits'/token)
        request={'schema':'warm_adaptation_saved_audit_request_v1','intent':intent_ref,
            'worker_receipt':{'path':self._within(result_ref['path']),'sha256':result_ref['sha256']},'output_dir':output}
        request_ref=self.write_remote_once(str(self.remote_root/'audit_requests'/(token+'.json')),request)
        capsule=self._within(intent['audit_capsule']['path'])
        argv=[self.settings['remote_python'],'-X','utf8','-B',capsule+'/saved_audit.py',
            '--request',request_ref['path'],'--request-sha256',request_ref['sha256'],
            '--freeze',self.settings['remote_freeze'],'--freeze-sha256',intent['study_binding']['freeze_sha256']]
        return self._python(own_launch_source(self._payload('audit',intent,request_ref,argv,output)))

    def statuses(self,managed):
        rows=[]
        for key,record in managed.items():
            rows.append({'id':key,'kind':record['kind'],'output_dir':self._within(record['output_dir']),'identity':record['identity']})
        return self._python(own_status_source(rows)) if rows else {}

    def fetch(self,path,expected_sha):
        remote=self._within(path);local=self.mirror.path(remote)
        s.require(s.hash64(expected_sha),'Expected artifact SHA')
        if local.exists():
            s.require(s.file_sha(local)==expected_sha,'Local fetched bytes drift');return local
        s.require(not self.simulation_only,'Synthetic fetch only pre-created labelled files')
        local.parent.mkdir(parents=True,exist_ok=True);pending=local.with_name(local.name+'.FETCH_PENDING')
        s.require(not pending.exists(),'Preserve incomplete download; no retry')
        result=subprocess.run(['scp',*self.options,self.host+':'+remote,str(pending)],capture_output=True,timeout=60,shell=False)
        s.require(result.returncode==0 and s.file_sha(pending)==expected_sha,'Invalid download retained')
        pending.replace(local);return local

    def raw_json(self,ref):
        return s.read_json(self.fetch(ref['path'],ref['sha256']))

    def fetch_worker_artifacts(self,receipt):
        for point in receipt['checkpoint_records']:
            for item in (point['checkpoint'],point['FIT_decode'],point['statistics']):self.fetch(item['path'],item['sha256'])
        self.fetch(receipt['scalar_trace']['path'],receipt['scalar_trace']['sha256'])

    def fetch_audit_artifacts(self,audit):
        for point in audit['saved_points']:
            item=point['query_prediction'];self.fetch(item['path'],item['sha256'])
