from pathlib import Path
import ast,json,hashlib,shutil,importlib.util,sys
R=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text('utf-8'))
def write(p,o):p.write_text(json.dumps(o,indent=2,allow_nan=False)+'\n','utf-8')
S=R/'model_dream/after_adaptive_knot_depth_feedback'
F=R/'model_dream/frozen_groupsort_cfd12fb922d3'
G=R/'reviews/WHOLE_FUNCTION_GROUPSORT_SOURCE_ROOT_REVIEW.json'
expected={'main.py':'cfd12fb922d39d84071aa64c539408ff599d1725ac0f5f07d9a630d8638079d0','actual_engineering/run.py':'d880836bc84f55fdc32d2c9c49916d72eaf00fb8ab963cafd8c8ba22a683ebf5','synthetic_contracts.py':'a4e06d42f9f57bb19ad818daf7cfef556ea8dfcadfd91f2134cb59b11d239cd9'}
assert all(sha(S/n)==h for n,h in expected.items())
plan=read(S/'PROPOSAL.json');assert all(sha(R/n)==h for n,h in plan['input_bindings'].items())
test=read(S/'SYNTHETIC_REPORT.json');assert test['status']=='SYNTHETIC_ONLY_PASS' and len(test['groups'])==10 and test['actual_official_fits']==0
receipt=R/'reviews/groupsort_numeric_20261003/NUMERIC_EXECUTION_RECEIPT.json';assert sha(receipt)=='78ade106fcc1a2b4cbe121abcdd587e1b12b3387226e8d82cdf011163b1bd89e'
history=read(S/'HISTORY_BINDINGS.json')['files'];assert all(sha(Path(v['path']))==v['sha256'] for v in history)
files=['main.py','MODEL_DECISION.md','PROTOCOL.md','PROPOSAL.json','HISTORY_BINDINGS.json','PRIMARY_SOURCE_RECEIPT.json','FEEDBACK_AUDIT.json','synthetic_contracts.py','SYNTHETIC_REPORT.json','actual_engineering/run.py']
assert not F.exists() and not (S/'actual_engineering/START.json').exists()
for n in files:
 p=F/n;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(S/n,p)
 if n.endswith('.py'):ast.parse(p.read_text('utf-8'))
from datetime import datetime,timezone
write(F/'SOURCE_FREEZE_MANIFEST.json',dict(time=datetime.now(timezone.utc).isoformat(),source_files={n:sha(F/n) for n in files},history_manifest_is_historical=True,scientific_source_unchanged=True,full_fit_performance_unknown=True))
write(G,dict(status='ROOT_SOURCE_APPROVED_FOR_ONE_PAIRED_INTERNAL_ENGINEERING',time=datetime.now(timezone.utc).isoformat(),snapshot=str(F),engineering_helper_sha256=sha(F/'actual_engineering/run.py'),proposal_sha256=sha(F/'PROPOSAL.json'),source_files={n:sha(F/n) for n in files},actual_training_authorized=True,formal_training_authorized=False,root_read_main_complete=True,root_read_actual_helper_complete=True,root_read_synthetic_protocol_proposal_decision=True,synthetic_groups_passed=10,numeric_receipt_sha256=sha(receipt),history_hash_bindings_verified=len(history),approved_fits=4,max_optimizer_updates=4096,max_learning_operator_svd_solves=32832,preimport_gib=5.9,reserve_gib=5,native_threads=1,total_busy_core_cap=20,outer_scored=False,candidate=False,scope='Single dev0 unconstrained versus all-affine spectral-ball GroupSort, original worker internal selection then ownfit refit and independent terminal/selected cold checks',metadata_correction='GroupSort globally nonexpansive; locally non-tie permutation, not globally distance preserving. Old authored status reports are historical.',actual_1024_path_still_unverified=True))
sp=importlib.util.spec_from_file_location('_root_start',R/'reviews/approve_recovery_and_local_rfm.py');m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m)
print(json.dumps(m.start('whole_function_groupsort',F/'actual_engineering/run.py',G,F/'actual_engineering/START.json')))

