"""Dedicated task transport; argv execution, preserved identities, no PID kills.

Construction makes no network call. Live calls require a root-reviewed new freeze.
SSH uses the existing task key/known-host paths without opening either file.
"""
import base64
import hashlib
import importlib.util
import json
import shlex
import subprocess
from pathlib import Path, PurePosixPath

HERE = Path(__file__).resolve().parent
TASK_REMOTE = HERE.parents[1] / 'gpu_breakthrough_20261003/remote.py'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical_hash(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode('utf-8')).hexdigest()


def worker_launch_source(payload):
    """The same argv/ownership launch code is exercised locally by engineering checks."""
    return '''import hashlib,json,os,subprocess,psutil,time
from pathlib import Path
p=''' + repr(payload) + '''
sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
assert sha(p['freeze_path'])==p['freeze_sha256']
assert sha(p['job_path'])==p['job_sha256']
out=Path(p['output']);assert not out.exists(),'Worker exclusively owns result output directory'
launch=Path(p['launch_dir']);launch.mkdir(parents=True,exist_ok=False)
intent=dict(schema='native_worker_launch_intent_v1',job_sha256=p['job_sha256'],argv=p['argv'],source_freeze_sha256=p['freeze_sha256'])
with (launch/'LAUNCH_INTENT.json').open('x') as f:json.dump(intent,f)
log=open(launch/'stdout.log','ab')
env=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',CUBLAS_WORKSPACE_CONFIG=':4096:8')
child=subprocess.Popen(p['argv'],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True,shell=False)
with (launch/'CHILD_CREATED.json').open('x') as f:
    json.dump(dict(schema='native_child_created_pending_identity_v1',pid=child.pid,expected_argv=p['argv'],job_sha256=p['job_sha256'],source_freeze_sha256=p['freeze_sha256'],identity_handshake_pending=True),f)
deadline=time.monotonic()+3
identity=None
while time.monotonic()<deadline:
    try:
        q=psutil.Process(child.pid)
        candidate=dict(pid=q.pid,created=q.create_time(),exe=q.exe(),cmdline=q.cmdline())
        if candidate['cmdline']==p['argv']:
            identity=candidate;break
    except psutil.NoSuchProcess:
        raise RuntimeError('Own child ended before exact argv identity handshake; launch intent preserved')
    except psutil.Error:
        pass
    time.sleep(.02)
assert identity is not None,'Own child argv identity handshake unresolved; no live launch claim'
receipt=dict(schema='native_worker_launch_receipt_v1',actually_launched=True,process_identity=identity,job_sha256=p['job_sha256'],source_freeze_sha256=p['freeze_sha256'],remote_output=str(out),remote_launch_directory=str(launch),remote_launch_identity_path=str(launch/'DRIVER.json'),argv=p['argv'],simulation_only=False)
with (launch/'DRIVER.json').open('x') as f:json.dump(receipt,f)
print(json.dumps(receipt))
'''


class NativeTransport:
    simulation_only = False

    def __init__(self, freeze, freeze_sha):
        self.freeze = freeze
        self.freeze_sha = freeze_sha
        self.settings = freeze['transport']
        assert sha(TASK_REMOTE) == self.settings['task_transport_sha256']
        spec = importlib.util.spec_from_file_location('dedicated_steel_transport', TASK_REMOTE)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.options, self.host = module.SSH_OPTIONS, module.HOST
        self.remote_root = PurePosixPath(self.settings['remote_root'])
        assert self.remote_root.is_absolute() and self.remote_root.name == 'model_dream_cycle_v1'
        self._within(self.settings['remote_freeze'])
        if self.settings.get('remote_worker'):
            self._within(self.settings['remote_worker'])
        assert PurePosixPath(self.settings['remote_python']).is_absolute()

    def _within(self, path):
        candidate = PurePosixPath(path)
        assert candidate.is_absolute() and '..' not in candidate.parts
        assert candidate.is_relative_to(self.remote_root), 'Remote path escaped dedicated study'
        return str(candidate)

    def _python(self, source, timeout=60):
        command = shlex.join([self.settings['remote_python'], '-X', 'utf8', '-B', '-'])
        result = subprocess.run(['ssh', *self.options, self.host, command],
            input=source.replace('\r\n', '\n').encode('utf-8'), capture_output=True,
            timeout=timeout, shell=False)
        if result.returncode:
            raise RuntimeError(result.stderr.decode('utf-8', 'replace')[-10000:])
        return json.loads(result.stdout.decode('utf-8'))

    def launch(self, job_path, job, argv, argv_sha):
        assert canonical_hash(argv) == argv_sha
        assert argv[:4] == [self.settings['remote_python'], '-X', 'utf8', '-B']
        assert argv[4] == self._within(job['capsule'].rstrip('/') + '/research_worker.py')
        assert argv[-4:] == ['--freeze', self.settings['remote_freeze'], '--freeze-sha', self.freeze_sha]
        assert argv[5:7] == ['--job', self._within(argv[6])]
        output = self._within(job['output'])
        self._within(job['capsule'])
        if job.get('resume'):
            self._within(job['resume']['checkpoint'])
            self._within(job['resume']['source_result']['path'])
        remote_job = self._within(argv[6])
        job_sha = sha(job_path)
        subprocess.run(['scp', *self.options, str(job_path), self.host + ':' + remote_job],
                       capture_output=True, check=True, timeout=60, shell=False)
        launch_dir = self._within(str(self.remote_root / 'launches' / PurePosixPath(output).name))
        payload = {'argv': argv, 'output': output, 'launch_dir': launch_dir, 'job_path': remote_job,
                   'job_sha256': job_sha, 'freeze_path': self.settings['remote_freeze'],
                   'freeze_sha256': self.freeze_sha, 'threads': 2}
        return self._python(worker_launch_source(payload))

    def statuses(self, managed):
        payload = []
        for item in managed:
            payload.append({'id': item['id'], 'output': self._within(item['remote_output']),
                            'identity': item['process_identity']})
        return self._python('''import base64,hashlib,json,psutil
from pathlib import Path
results={}
for item in ''' + repr(payload) + ''':
    out=Path(item['output']);value={}
    for kind,name in [('result','RESULT.json'),('failed','FAILED.json')]:
        f=out/name
        if f.exists():
            raw=f.read_bytes();value[kind]=json.loads(raw);value[kind+'_sha256']=hashlib.sha256(raw).hexdigest();value[kind+'_bytes_base64']=base64.b64encode(raw).decode();value[kind+'_path']=str(f)
    ident=item['identity']
    try:
        q=psutil.Process(ident['pid']);value['alive']=q.create_time()==ident['created'] and q.exe()==ident['exe'] and q.cmdline()==ident['cmdline']
    except psutil.NoSuchProcess:value['alive']=False;value['identity_status']='confirmed_absent'
    except psutil.Error as error:value['alive']=None;value['identity_status']='unknown';value['identity_error']=type(error).__name__
    results[item['id']]=value
print(json.dumps(results))
''')

    def fetch(self, remote_path, local_path, expected_sha):
        remote_path = self._within(remote_path)
        local_path = Path(local_path)
        assert local_path.resolve().is_relative_to(HERE)
        if local_path.exists():
            assert sha(local_path) == expected_sha, 'Existing downloaded artifact differs'
            return local_path
        local_path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(['scp', *self.options, self.host + ':' + remote_path, str(local_path)],
                       capture_output=True, check=True, timeout=60, shell=False)
        assert sha(local_path) == expected_sha, 'Downloaded bytes do not match worker receipt'
        return local_path

    def audit_saved(self, result_remote_path, result_sha, job, record, local_dir):
        """Run one frozen fresh decoder with ZERO updates/backward calls."""
        result_remote_path = self._within(result_remote_path)
        stem = job['chain'] + '__to' + str(job['target_steps']).zfill(5) + '__step' + str(record['step']).zfill(5)
        request_path = self._within(str(self.remote_root / 'audit_requests' / (stem + '.json')))
        output = self._within(str(self.remote_root / 'audits' / (stem + '.json')))
        request = {'schema': 'model_dream_saved_decoder_request_v1', 'capsule': self._within(job['capsule']),
            'source_result': {'path': result_remote_path, 'sha256': result_sha},
            'checkpoint_record': record, 'output': output}
        argv = [self.settings['remote_python'], '-X', 'utf8', '-B',
                self._within(job['capsule'].rstrip('/') + '/research_worker.py'), '--audit-request', request_path,
                '--freeze', self.settings['remote_freeze'], '--freeze-sha', self.freeze_sha]
        payload = {'request_path': request_path, 'request': request, 'output': output, 'argv': argv}
        metadata = self._python('''import hashlib,json,subprocess
from pathlib import Path
p=''' + repr(payload) + '''
request=Path(p['request_path']);request.parent.mkdir(parents=True,exist_ok=True)
output=Path(p['output']);output.parent.mkdir(parents=True,exist_ok=True)
assert not request.exists() and not output.exists(),'Existing saved decoder request preserved; no retry'
with request.open('x') as f:json.dump(p['request'],f,ensure_ascii=False)
r=subprocess.run(p['argv'],stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.PIPE,shell=False,timeout=90)
if r.returncode:raise RuntimeError(r.stderr.decode('utf-8','replace')[-8000:])
raw=output.read_bytes()
print(json.dumps(dict(path=str(output),sha256=hashlib.sha256(raw).hexdigest())))
''', timeout=100)
        local = self.fetch(metadata['path'], Path(local_dir) / ('SAVED_DECODER_' + str(record['step']).zfill(5) + '.json'), metadata['sha256'])
        audit = json.loads(local.read_text(encoding='utf-8-sig'))
        assert audit['schema'] == 'model_dream_saved_decoder_audit_v1' and audit['passed'] is True
        assert audit['actual_AdamW_updates'] == audit['actual_backward_calls'] == 0
        assert audit['fresh_decoder_byteexact'] and audit['FIT_diagnostic_exact'] and audit['training_state_unchanged']
        assert audit['source_freeze_sha256'] == self.freeze_sha and audit['source_result_sha256'] == result_sha
        assert audit['chain'] == job['chain'] and audit['method'] == job['method']
        assert audit['worker_source_hashes'] == self.freeze['worker_source_hashes']
        assert audit['checkpoint_sha256'] == record['checkpoint_sha256']
        assert audit['complete_state_sha256'] == record['complete_state_sha256']
        assert audit['prediction_array_sha256'] == record['prediction_array_sha256'] and audit['query_truth_read'] is False
        return {'path': str(local), 'sha256': metadata['sha256'], 'zero_updates': True}
