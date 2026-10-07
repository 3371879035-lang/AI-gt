"""One authorized freeze + native detached fixed f0 pair; never repeat launch."""
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
TASK = Path(r'D:\AI+钢铁\research\gpu_breakthrough_20261003')
sys.path.insert(0, str(TASK))
from remote import run, upload
import runtime_common as common

RROOT = '/home/ubuntu/ai_gt_gpu_20261003/cold_sam_f0_v1'
RPY = '/home/ubuntu/ai_gt_gpu_20261003_venv/bin/python'
PROPOSAL_SHA = '8b7cdcfce80f42392f55e7842ee3d0aa12471c328a5fdbaaa46a9eb7c46d3dd5'

def main():
    if sys.executable.lower() != r'D:\python\python.exe'.lower():
        raise ValueError('Only existing Dpython is authorized locally')
    if any((HERE / n).exists() for n in ('FREEZE.json', 'PRE_LAUNCH.json', 'LAUNCH.json')):
        raise FileExistsError('Preserve one-time freeze/launch receipts; no automatic retry')
    capsule = HERE / 'private_runtime_capsule_f0_v1'
    manifest, cap_sha = common.validate_capsule(capsule)
    staging = common.read(HERE / 'STAGING.json')
    gate = common.read(HERE / 'CUDA_ENGINEERING_GATE_REMOTE.json')
    if staging['capsule_manifest_sha256'] != cap_sha or not gate['receipt']['passed']:
        raise ValueError('Actual staged capsule / CUDA gate is not valid')
    if gate['receipt']['source_hashes'] != manifest['source_hashes'] or gate['receipt']['capsule_manifest_sha256'] != cap_sha:
        raise ValueError('Actual CUDA source binding differs')
    for name, digest in manifest['source_hashes'].items():
        if common.sha(HERE / name) != digest:
            raise ValueError('Reviewed local source changed after actual CUDA gate: ' + name)
    closed = TASK / 'conditional_energy_v2/reviews/ROOT_CONDITIONAL_ENERGY_BATCH_CLOSED.json'
    proposal = HERE.parent / 'MODEL_SELECTED_NEXT_MECHANISM_PROPOSAL.json'
    if common.sha(closed) != common.ROOT_CLOSED_SHA or common.sha(proposal) != PROPOSAL_SHA:
        raise ValueError('Actual old root closure / independent fixed proposal differs')
    freeze = dict(schema='cold_sam_research_freeze_v1', status='valid',
        capsule_manifest_sha256=cap_sha, source_hashes=manifest['source_hashes'],
        packet_sha256=common.PACKET_SHA, **common.PLAN,
        final_cuda_gate=dict(path=RROOT + '/cuda_engineering_v1/CUDA_ENGINEERING_GATE.json', sha256=gate['sha256']),
        root_closed_review_sha256=common.ROOT_CLOSED_SHA, proposal_sha256=PROPOSAL_SHA)
    common.write(HERE / 'FREEZE.json', freeze)
    freeze_sha = common.sha(HERE / 'FREEZE.json')
    remote_freeze = RROOT + '/RESEARCH_FREEZE.json'
    run('python3 -', f"from pathlib import Path\np=Path({remote_freeze!r})\nassert not p.exists(), 'Preserve existing remote freeze'\n")
    upload(HERE / 'FREEZE.json', remote_freeze)
    raw = run(RPY + ' -X utf8 -B -', f'''import json,sys
from pathlib import Path
sys.path.insert(0,{RROOT+'/capsule'!r})
import runtime_common as c
m,f,d=c.validate_freeze({RROOT+'/capsule'!r},{remote_freeze!r})
assert d=={freeze_sha!r}
print(json.dumps(dict(valid=True,freeze_sha256=d,capsule_manifest_sha256=c.sha(Path({RROOT+'/capsule'!r})/'CAPSULE.json'))))
''', timeout=60)
    verified = json.loads(raw.decode('utf-8'))
    common.write(HERE / 'FREEZE_REMOTE_VERIFIED.json', verified)
    command = [RPY, '-X', 'utf8', '-B', RROOT + '/capsule/research_controller.py',
        '--capsule', RROOT + '/capsule', '--freeze', remote_freeze,
        '--output', RROOT + '/research_run_v1', '--device', 'cuda:0']
    pre = dict(schema='cold_sam_unique_native_launch_pre_v1', own_identity=common.own_identity(),
        created_at_utc=datetime.now(timezone.utc).isoformat(), launcher_source_sha256=common.sha(__file__),
        command=command, remote_root=RROOT, remote_freeze=remote_freeze,
        freeze_sha256=freeze_sha, capsule_manifest_sha256=cap_sha, plan=common.PLAN,
        CUDA_gate_sha256=gate['sha256'], root_closed_review_sha256=common.ROOT_CLOSED_SHA,
        proposal_sha256=PROPOSAL_SHA, unique_dispatch=True, query_truth_transferred=False)
    common.write(HERE / 'PRE_LAUNCH.json', pre)
    script = f'''import json,os,subprocess,sys
from pathlib import Path
root=Path({RROOT!r});capsule=root/'capsule'
sys.path.insert(0,str(capsule))
import runtime_common as c
m,f,d=c.validate_freeze(capsule,root/'RESEARCH_FREEZE.json')
assert d=={freeze_sha!r}
assert not (root/'research_run_v1').exists(), 'Do not launch into existing output'
for name in ('NATIVE_LAUNCH_PRE.json','NATIVE_LAUNCH.json','controller.stdout.log','controller.stderr.log'):
 assert not (root/name).exists(), 'Unique launch receipt or logs already exist'
command={command!r}
pre=dict(own_identity=c.own_identity(),command=command,freeze_sha256=d,
 capsule_manifest_sha256=c.sha(capsule/'CAPSULE.json'),source_hashes=m['source_hashes'],
 plan=c.PLAN,query_truth_transferred=False,unique_dispatch=True)
c.write(root/'NATIVE_LAUNCH_PRE.json',pre)
env=os.environ.copy()
env.update(PYTHONDONTWRITEBYTECODE='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',NUMEXPR_NUM_THREADS='2')
with (root/'controller.stdout.log').open('xb') as out,(root/'controller.stderr.log').open('xb') as err:
 p=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=out,stderr=err,
  cwd=str(capsule),env=env,start_new_session=True)
receipt=dict(schema='cold_sam_unique_native_launch_v1',launcher_identity=pre['own_identity'],
 native_created_controller_pid=p.pid,command=command,freeze_sha256=d,
 capsule_manifest_sha256=pre['capsule_manifest_sha256'],source_hashes=m['source_hashes'],
 output=str(root/'research_run_v1'),controller_identity_authority=str(root/'research_run_v1/CONTROLLER_STARTED.json'),
 controller_result_authority=str(root/'research_run_v1/RESULT.json'),
 no_restart=True,query_truth_transferred=False,authorized_total_updates=2000)
c.write(root/'NATIVE_LAUNCH.json',receipt)
print(json.dumps(receipt))
'''
    raw = run(RPY + ' -X utf8 -B -', script, timeout=60)
    receipt = json.loads(raw.decode('utf-8'))
    common.write(HERE / 'LAUNCH.json', receipt)
    print(json.dumps(dict(launched=True,pid=receipt['native_created_controller_pid'],
        remote_output=receipt['output'],freeze_sha256=freeze_sha)))

if __name__ == '__main__':
    main()
