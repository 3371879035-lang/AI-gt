import hashlib,json,shutil
from pathlib import Path
from datetime import datetime,timezone

base=Path(__file__).resolve().parent
controller=base.parents[1]/'controller_v1'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
ref=lambda p:dict(path=str(p),sha256=sha(p))
diagnosis_path=base/'transfer_fault_v1'/'RECEIPT.json'
diagnosis=json.loads(diagnosis_path.read_text('utf-8-sig'))
assert sha(diagnosis_path)=='fa8adb568500fd2eb7829c95bea916eb5dd9db0344963db0e9aecf8d10bc75c4'
config_path=base/'RUNTIME_CONFIG.json'
config=json.loads(config_path.read_text('utf-8-sig'))
assert sha(config_path)=='b4687c02f2fa3bba873abe5c4dd84707cfe0e52edaa497a1b1c57d845847e2cf'
run=Path(config['run_directory'])
snap19=run/'snapshots'/'00000019.json';snap20=run/'snapshots'/'00000020.json'
assert sha(snap19)=='d4751c4d531a977099f5d0929796a2f6ae5a736efaaf432fdbea2646ddfba0b8'
assert sha(snap20)=='ba6342473ae000374cd1cf934a0afffa1c46f43da51b9a3eef13b4205d20d3bb'
probe=diagnosis['transfer_probe']
assert probe['returncode']==0 and probe['expected_hash_exact']
download=Path(probe['diagnostic_destination'])
expected=probe['remote_reference']['sha256']
assert sha(download)==expected
target=run/'mirror'/'outputs'/'repeat_f0_inner__marginal_tether'/'adaptation_000000_to_006000'/'step_006000_FIT_decode.npz'
assert not target.exists() and not target.with_name(target.name+'.FETCH_PENDING').exists()
pending=target.with_name(target.name+'.ROOT_VERIFIED_PENDING')
assert not pending.exists()
shutil.copyfile(download,pending)
assert sha(pending)==expected
pending.replace(target)
assert sha(target)==expected
assert sha(snap19)=='d4751c4d531a977099f5d0929796a2f6ae5a736efaaf432fdbea2646ddfba0b8'
assert sha(snap20)=='ba6342473ae000374cd1cf934a0afffa1c46f43da51b9a3eef13b4205d20d3bb'
wrapper=controller/'recover_download_attention.py'
assert sha(wrapper)=='71019d020d1fbd47c39cd985267017bd115e686dab4de902591f0f59292b15eb'
for name,h in config['native_source_hashes'].items():assert sha(controller/name)==h
admission=dict(schema='root_warm_download_recovery_admission_v1',status='ADMITTED',scope='transport_and_ledger_only',
 at_utc=datetime.now(timezone.utc).isoformat(),config=ref(config_path),last_valid_snapshot=ref(snap19),fault_snapshot=ref(snap20),
 transfer_diagnosis=ref(diagnosis_path),repaired_artifact=ref(target),recovery_source_sha256=sha(wrapper),
 original_native_source_hashes=config['native_source_hashes'],new_ledger_directory=str(controller/'runtime_warm_recovery_download_v1'),
 first_download_failure_cause='UNKNOWN; original subprocess stdout/stderr were not retained; independent same-reference transfer subsequently passed exact SHA',
 original_freeze_and_policy_unchanged=True,fault_evidence_retained=True,additional_model_updates=0,
 completed_training_repeats_authorized=0,remaining_first_launch_updates_authorized_under_original_contract=24000,
 root_admitted_scientific_budget_unchanged=72000,completed_worker_reports_before_saved_audit=48000,
 audited_new_updates_at_admission=0,query_truth_transferred=False,worker_and_decoder_source_unchanged=True,
 recovery_ledger_parent_is_snapshot19=True,original_fault20_remains_at_original_path=True,
 independent_source_review_required_before_launch=True)
path=base/'DOWNLOAD_RECOVERY_ADMISSION.json'
assert not path.exists()
path.write_text(json.dumps(admission,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(dict(admission=ref(path),repaired_artifact=ref(target),model_constructions=0,training_launches=0,optimizer_updates=0)))
