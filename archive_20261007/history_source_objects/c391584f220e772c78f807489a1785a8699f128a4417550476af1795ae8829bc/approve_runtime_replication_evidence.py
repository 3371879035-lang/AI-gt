"""Explicit root-read source and small aggregate whitelist; private execution stays local."""
from pathlib import Path
import json,hashlib,sys
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R));import publication
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
selected=['reviews/freeze_companion_fixed26.py','reviews/launch_companion_fixed26.py','reviews/review_companion_fixed26_results.py','reviews/freeze_fishr_runtime_v2.py','reviews/launch_fishr_runtime_v2.py','reviews/review_fishr_results.py','reviews/update_parallel_runtime_state.py','reviews/approve_runtime_replication_evidence.py','reviews/PHYSICAL_COMPANION_FIXED26_ROOT_FREEZE_REVIEW.json','reviews/PHYSICAL_COMPANION_FIXED26_RUNTIME_FINAL_INDEPENDENT_REVIEW.json','reviews/PHYSICAL_COMPANION_FIXED26_PUBLIC_COMPACT.json','reviews/FISHR_RUNTIME_V2_ROOT_FREEZE_REVIEW.json','reviews/FISHR_PUBLIC_COMPACT.json']
B='model_dream/frozen_companion_fixed26_767640b47ce4/'
selected += [B+n for n in ('main.py','source.py','adapter/main.py','actual_engineering/run.py','actual_engineering/reservations.py','actual_engineering/resource_guard.py','actual_engineering/cold_attempts.py','actual_engineering/execution_mutex.py','actual_engineering/ROOT_GATE.json','actual_engineering/GENERATED_REPORT.json','actual_engineering/MECHANICAL_PATCH_REPORT.json')]
A='model_dream/frozen_fishr_77115b2b12ff/'
selected += [A+n for n in ('main.py','PROPOSAL.json','PRIMARY_SOURCE_AUDIT.json','GENERATED_TEST_REPORT.json','SYNTHETIC_REPORT.json','test_generated.py','test_tensor_contracts.py','runtime_v2/science/main.py','runtime_v2/run.py','runtime_v2/reservations.py','runtime_v2/resource_guard.py','runtime_v2/cold_attempts.py','runtime_v2/execution_mutex.py','runtime_v2/ROOT_GATE.json','runtime_v2/GENERATED_REPORT.json','runtime_v2/GENERATED_REPLAY_REPORT.json','runtime_v2/MECHANICAL_PATCH_REPORT.json')]
p=R/'PUBLICATION_APPROVED_SOURCE_FILES.json';by={x['path']:x for x in read(p)}
by.pop(A+'PROTOCOL.md',None) # Publisher intentionally admits py/txt/json; prose stays local.
for rel in selected:
 f=R/rel
 if not f.is_file() or len(f.read_bytes())>350000:raise RuntimeError('Missing/oversized rootread source '+rel)
 if f.suffix=='.json':publication.check_json(read(f))
 by[rel]=dict(path=rel,sha256=sha(f))
p.write_text(json.dumps(list(by.values()),ensure_ascii=False,indent=2)+'\n','utf-8');print(json.dumps(dict(new_reviewed_paths=len(selected),total_approved=len(by),private_rows_coefficients_models_added=False)))
