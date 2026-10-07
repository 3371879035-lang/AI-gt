"""Preserve accidental own runtime_common bytecode outside immutable capsule."""
from pathlib import Path
import json
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,r'D:\AI+钢铁\research\gpu_breakthrough_20261003')
sys.path.insert(0,str(HERE.parent/'cold_sam_v1'))
from remote import run
import runtime_common as c
if sys.executable.lower()!=r'D:\python\python.exe'.lower():raise ValueError('Existing Dpython only')
if (HERE/'BYTECODE_CORRECTION_RECEIPT.json').exists():raise FileExistsError('No repeat quarantine')
script='''from pathlib import Path
import hashlib,json,shutil
root=Path('/home/ubuntu/ai_gt_gpu_20261003/cold_sam_f0_v1').resolve()
capsule=root/'capsule';cache=capsule/'__pycache__'
assert cache.is_dir() and not cache.is_symlink()
assert cache.resolve().is_relative_to(capsule.resolve())
entries=list(cache.iterdir())
assert len(entries)==1 and entries[0].is_file() and not entries[0].is_symlink()
assert entries[0].name=='runtime_common.cpython-310.pyc', 'Unexpected artifact requires independent diagnosis'
manifest=json.loads((capsule/'CAPSULE.json').read_text())
before={name:hashlib.sha256((capsule/name).read_bytes()).hexdigest() for name in manifest['source_hashes']}
assert before==manifest['source_hashes']
assert hashlib.sha256((capsule/'input_packet.pt').read_bytes()).hexdigest()==manifest['packet']['sha256']
artifact=dict(name=entries[0].name,sha256=hashlib.sha256(entries[0].read_bytes()).hexdigest(),mtime=entries[0].stat().st_mtime,bytes=entries[0].stat().st_size)
quarantine=root/'recovery_prepare_bytecode_quarantine_v1'
assert not quarantine.exists()
quarantine.mkdir()
shutil.move(str(cache),str(quarantine/'__pycache__'))
after={name:hashlib.sha256((capsule/name).read_bytes()).hexdigest() for name in manifest['source_hashes']}
assert before==after
import sys
sys.path.insert(0,str(capsule))
import runtime_common as c
m,f,d=c.validate_freeze(capsule,root/'RESEARCH_FREEZE.json')
receipt=dict(artifact_preserved=artifact,quarantine=str(quarantine),source_hashes_before=before,source_hashes_after=after,
 original_capsule_restored_to_exact_whitelist=True,original_freeze_sha256=d,old_freeze_source_packet_unchanged=True,
 cause='Own staging diagnostic python3 omitted -B before runtime_common import',
 staging_phase_failed_before_remote_new_directory_or_upload_or_preflight=True,
 recovery_AdamW_updates=0,original_FIT_log_failure_cause_still_unknown=True,only_owned_bytecode_moved=True)
c.write(quarantine/'RECEIPT.json',receipt)
print(json.dumps(receipt))
'''
wrapper=json.loads(run('python3 -B -',script).decode('utf-8'))
c.write(HERE/'BYTECODE_CORRECTION_RECEIPT.json',wrapper)
c.write(HERE/'RECOVERY_STAGING_FAILED_v1.json',dict(error='Capsule contains an unlisted directory',
 failed_stage='Own stale bytecode creation at common import; before remote dir/observer/preflight/research',
 original_staging_sha256=c.sha(HERE/'RECOVERY_STAGING.json'),
 source_capsule_freeze_packet_unchanged=True,recovery_updates=0,no_training_retry=True,
 correction_receipt_sha256=c.sha(HERE/'BYTECODE_CORRECTION_RECEIPT.json')))
print('Own bytecode artifact quarantined and retained; original 10-file capsule, freeze, packet and sources exact.')
