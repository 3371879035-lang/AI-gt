"""Bind a new same-FIT CPU T2 parent foundation; no fitting by this preparer."""
import hashlib,json,datetime
from pathlib import Path
import psutil
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
expected={
 'windows_t2_runner.py':'a5af3a09f19003a6968db005f77945c7bd1a57dd16c3e536a91ef9118e821887',
 'WINDOWS_T2_CONTRACT.json':'690e95a693935f688ff04745ba8dbe758d867359cd876626c445e9600b0b8502',
 'WINDOWS_T2_DELIVERY.json':'a9f1cde9bfe8c3857e4d91ae9e3ca7775cbca2fa9a818894542227ccf8c57765'}
for n,h in expected.items():assert sha(ROOT/n)==h
out=ROOT/'cold_t2_windows_run_v1'
assert not out.exists() and not (ROOT/'WINDOWS_COLD_CONTROL_LAUNCH.json').exists()
memory=psutil.virtual_memory();cpu=psutil.cpu_percent(interval=1)
assert memory.available>6*2**30,'Keep resources for other applications; do not start below 6GiB free'
core=psutil.Process().cpu_affinity()[0]
contract=json.loads((ROOT/'WINDOWS_T2_CONTRACT.json').read_text())
for n,h in contract['capsule_files'].items():assert sha(ROOT/'cold_source_capsule'/n)==h
freeze=dict(created_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
 schema='new_cold_T2_parent_foundation_Windows_v1',runner_and_contract_hashes=expected,
 capsule_manifest_sha256=sha(ROOT/'cold_source_capsule/MANIFEST.json'),
 output_root=str(out),cpu_core=core,workers=1,threads=1,priority='BELOW_NORMAL_PRIORITY_CLASS',
 local_python='D:\\python\\python.exe',actual_expected_updates=33840,
 ordinary_source_epochs_unchanged=True,source_configs_unchanged=True,
 GPU_model=False,old_weights_used=False,query_truth_only_local_scorer=True,
 warm_teacher_or_strong_W07_C063_control_claimed=False,
 own_GPU_training_sources_or_software_changed=False,
 resource_at_launch=dict(whole_machine_CPU_percent=cpu,free_RAM_GiB=memory.available/2**30))
destination=ROOT/'WINDOWS_COLD_CONTROL_FREEZE.json'
assert not destination.exists()
destination.write_bytes((json.dumps(freeze,ensure_ascii=False,indent=2)+'\n').encode('utf-8'))
print(json.dumps(dict(approved=True,cpu_core=core,CPU_only=True,source_hashes_bound=True)))
