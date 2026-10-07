"""Whitelist source + lawful f0 FIT capsule; one CUDA engineering gate only.

Runs locally with Dpython and the task's existing SSH helper/remote environment.
Does not create a research freeze or launch the fixed1000-update research pair.
"""
from datetime import datetime,timezone
import ast
import hashlib
import json
from pathlib import Path
import shutil
import sys
import zipfile

HERE=Path(__file__).resolve().parent
TASK=Path(r'D:\AI+钢铁\research\gpu_breakthrough_20261003')
sys.path.insert(0,str(TASK))
from remote import run,upload
import runtime_common as common

RROOT='/home/ubuntu/ai_gt_gpu_20261003/cold_sam_f0_v1'
RPY='/home/ubuntu/ai_gt_gpu_20261003_venv/bin/python'

def main():
    if sys.executable.lower()!=r'D:\python\python.exe'.lower():raise ValueError('Only existing Dpython is authorized locally')
    if (HERE/'STAGING.json').exists():raise FileExistsError('Do not stage or run engineering twice')
    capsule=HERE/'private_runtime_capsule_f0_v1'
    if capsule.exists():raise FileExistsError('Preserve existing source capsule')
    capsule.mkdir();(capsule/'source').mkdir()
    for name in common.SOURCE_FILES:
        source=HERE/name
        ast.parse(source.read_text(encoding='utf-8'),filename=str(source))
        shutil.copyfile(source,capsule/name)
    packet=TASK/'conditional_energy_v2/input_packets/repeat_f0_inner.pt'
    if common.sha(packet)!=common.PACKET_SHA:raise ValueError('Current f0 packet changed')
    shutil.copyfile(packet,capsule/'input_packet.pt')
    original=common.read(HERE/'ENGINEERING_GATE_CPU.json')
    fit_digest=original['fold_records'][0]['FIT_ids_sha256']
    proposal=HERE.parent/'MODEL_SELECTED_NEXT_MECHANISM_PROPOSAL.json'
    closed=TASK/'conditional_energy_v2/reviews/ROOT_CONDITIONAL_ENERGY_BATCH_CLOSED.json'
    if common.sha(proposal)!='8b7cdcfce80f42392f55e7842ee3d0aa12471c328a5fdbaaa46a9eb7c46d3dd5' \
            or common.sha(closed)!=common.ROOT_CLOSED_SHA:
        raise ValueError('Fixed proposer or root batch closure differs')
    source_hashes={name:common.sha(capsule/name) for name in common.SOURCE_FILES}
    manifest=dict(schema='cold_sam_private_capsule_v1',source_hashes=source_hashes,
        packet=dict(file='input_packet.pt',sha256=common.PACKET_SHA,scope='repeat_f0_inner',FIT_rows=1468,query_rows=368,
                    FIT_ids_sha256=fit_digest,query_truth_physically_absent=True),plan=common.PLAN,
        prerequisites=dict(math_gate_sha256=common.sha(HERE.parent/'SAM_PRIMITIVE_CHECKS_v2.json'),
                           CPU_composite_gate_sha256=common.sha(HERE/'ENGINEERING_GATE_CPU_v2.json'),
                           proposal_sha256=common.sha(proposal)))
    common.write(capsule/'CAPSULE.json',manifest)
    _,manifest_sha=common.validate_capsule(capsule)
    archive=HERE/'cold_sam_source_FIT_f0_v1.zip'
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for name in sorted(set(common.SOURCE_FILES)|{'input_packet.pt','CAPSULE.json'}):
            z.write(capsule/name,name)
    staging=dict(schema='cold_sam_source_FIT_f0_staging_v1',created_at_utc=datetime.now(timezone.utc).isoformat(),
        own_identity=common.own_identity(),entry_sha256=common.sha(__file__),
        local_capsule=str(capsule),remote_root=RROOT,remote_capsule=RROOT+'/capsule',remote_python=RPY,
        source_hashes=source_hashes,capsule_manifest_sha256=manifest_sha,packet_sha256=common.PACKET_SHA,
        source_archive_sha256=common.sha(archive),source_archive_bytes=archive.stat().st_size,
        metrics_labels_or_model_weights_transferred=False,FIT_packet_transferred=True,
        research_training_started=False,engineering_declared_updates=10,engineering_declared_backward_calls=18)
    common.write(HERE/'STAGING.json',staging)
    run('python3 -',f'''from pathlib import Path
import json
p=Path({RROOT!r})
if p.exists():raise RuntimeError('New independent stage alreadyexists;do notoverwrite')
p.mkdir(parents=True)
print(json.dumps(dict(created=str(p))))
''')
    upload(archive,RROOT+'/source_FIT_f0.zip')
    script=f'''import hashlib,json,sys,zipfile
from pathlib import Path
root=Path({RROOT!r});archive=root/'source_FIT_f0.zip'
assert hashlib.sha256(archive.read_bytes()).hexdigest()=={common.sha(archive)!r}
allowed={sorted(set(common.SOURCE_FILES)|{'input_packet.pt','CAPSULE.json'})!r}
with zipfile.ZipFile(archive) as z:
 assert sorted(z.namelist())==allowed
 assert all(not n.startswith('/') and '..' not in Path(n).parts for n in z.namelist())
 z.extractall(root/'capsule')
sys.path.insert(0,str(root/'capsule'))
import runtime_common
m,digest=runtime_common.validate_capsule(root/'capsule')
assert digest=={manifest_sha!r}
print(json.dumps(dict(verified=True,capsule_manifest_sha256=digest,source_hashes=m['source_hashes'],packet_sha256=m['packet']['sha256'])))
'''
    raw=run(RPY+' -X utf8 -B -',script,timeout=60)
    verified=json.loads(raw.decode('utf-8'))
    common.write(HERE/'STAGING_VERIFIED.json',verified)
    command=f'CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONDONTWRITEBYTECODE=1 {RPY} -X utf8 -B {RROOT}/capsule/cuda_contract_gate.py --capsule {RROOT}/capsule --output {RROOT}/cuda_engineering_v1'
    common.write(HERE/'CUDA_GATE_DISPATCH.json',dict(command=command,remote_output=RROOT+'/cuda_engineering_v1',
        capsule_manifest_sha256=manifest_sha,source_hashes=source_hashes,one_dispatch_only=True,
        research_training_updates=0,root_closed_review_sha256=common.ROOT_CLOSED_SHA))
    try:
        run(command,timeout=120)
        raw=run('python3 -',f'''from pathlib import Path
import json,hashlib
p=Path({RROOT+'/cuda_engineering_v1/CUDA_ENGINEERING_GATE.json'!r})
b=p.read_bytes();r=json.loads(b)
print(json.dumps(dict(receipt=r,sha256=hashlib.sha256(b).hexdigest())))
''')
        wrapper=json.loads(raw.decode('utf-8'))
        common.write(HERE/'CUDA_ENGINEERING_GATE_REMOTE.json',wrapper)
        r=wrapper['receipt']
        if not r['passed'] or r['source_hashes']!=source_hashes or r['capsule_manifest_sha256']!=manifest_sha \
                or r['packet_sha256']!=common.PACKET_SHA or r['counts']!={'actual_AdamW_engineering_steps':10,'actual_backward_calls':18}:
            raise RuntimeError('Actual CUDA engineering receipt binding/counters differ')
        common.write(HERE/'CUDA_GATE_COMPLETE.json',dict(passed=True,remote_receipt=RROOT+'/cuda_engineering_v1/CUDA_ENGINEERING_GATE.json',
            remote_receipt_sha256=wrapper['sha256'],local_receipt_wrapper=str(HERE/'CUDA_ENGINEERING_GATE_REMOTE.json'),
            capsule_manifest_sha256=manifest_sha,source_hashes=source_hashes,research_training_updates=0,
            root_closed_review_sha256=common.ROOT_CLOSED_SHA))
        print(json.dumps(dict(passed=True,remote_root=RROOT,capsule_manifest_sha256=manifest_sha,
                             remote_gate_sha256=wrapper['sha256'],research_training_updates=0)))
    except BaseException as error:
        common.write(HERE/'CUDA_DISPATCH_FAILED.json',dict(passed=False,error=repr(error),remote_root=RROOT,
            capsule_manifest_sha256=manifest_sha,source_hashes=source_hashes,
            research_training_updates=0,no_research_launch=True))
        raise

if __name__=='__main__':main()
