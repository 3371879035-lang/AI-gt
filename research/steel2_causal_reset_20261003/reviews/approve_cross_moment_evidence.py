"""Publish only personally reviewed frozen source and compact aggregate evidence."""
from pathlib import Path
import json,hashlib,sys
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
import publication
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
F='model_dream/frozen_cross_moment_fccea6af28bc/'
selected=['reviews/freeze_cross_moment.py','reviews/launch_cross_moment.py','reviews/review_cross_moment_results.py',
 'reviews/update_cross_moment_state.py','reviews/review_resource_queue_findings.py','reviews/approve_cross_moment_evidence.py',
 'reviews/CROSS_MOMENT_ROOT_FREEZE_REVIEW.json','reviews/CROSS_MOMENT_ROOT_ENGINEERING_RESULT_REVIEW.json',
 'reviews/RESOURCE_QUEUE_ROOT_REVIEW.json','model_dream/parent_world_causal_diagnostic/CROSS_MOMENT_ADAPTER_INDEPENDENT_REVIEW.json']
selected += [F+n for n in ('source.py','PROTOCOL.json','HISTORY_BINDINGS.json','engineering/TENSOR_CONTRACT_REPORT.json','engineering/test_tensor_contracts.py',
 'adapter/main.py','adapter/run.py','adapter/resource_guard.py','adapter/cold_attempts.py','adapter/execution_mutex.py',
 'adapter/ENGINEERING_SOURCE_REPORT.json','adapter/GENERATED_REPLAY_REPORT.json','adapter/ANCESTRY_BINDINGS.json','adapter/test_generated_adapter.py','adapter/ROOT_GATE.json')]
p=R/'PUBLICATION_APPROVED_SOURCE_FILES.json';items=json.loads(p.read_text(encoding='utf-8'));by={x['path']:x for x in items}
for rel in selected:
 f=R/rel
 if not f.is_file() or len(f.read_bytes())>350000:raise RuntimeError('Missing or nonconcise reviewed file '+rel)
 if f.suffix=='.json':publication.check_json(json.loads(f.read_text(encoding='utf-8-sig')))
 by[rel]=dict(path=rel,sha256=sha(f))
p.write_text(json.dumps(list(by.values()),ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps(dict(new_reviewed_paths=len(selected),total_approved=len(by),private_models_rows_coefficients_added=False)))
