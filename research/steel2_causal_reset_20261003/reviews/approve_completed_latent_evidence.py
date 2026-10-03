"""Explicit reviewed source/aggregate approval, with no private evidence inclusion."""
from pathlib import Path
import json,hashlib,sys
R=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(R))
import publication
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
selected=[
 'reviews/monitor_open_frontiers.py','HISTORY_DEFECTS_AND_RESEARCH_RESET.txt',
 'reviews/review_latent_pool_results.py','reviews/review_parent_world_diagnostic.py',
 'reviews/update_latent_pool_state.py','reviews/approve_completed_latent_evidence.py',
 'reviews/freeze_latent_pool_v3.py','reviews/launch_latent_pool_v3.py',
 'reviews/gate_latent_pool_json_recovery.py','reviews/gate_parent_world_diagnostic.py',
 'reviews/LATENT_POOL_V3_ROOT_FREEZE_REVIEW.json','reviews/LATENT_POOL_RUNTIME_V3_INDEPENDENT_REVIEW.json',
 'reviews/LATENT_POOL_PARENT_ROOT_BOUNDARY_COMPACT.json',
 'reviews/LATENT_POOL_JSON_RECOVERY_ROOT_GATE_REVIEW.json',
 'reviews/LATENT_POOL_ROOT_ENGINEERING_RESULT_REVIEW.json',
 'reviews/PARENT_WORLD_DIAGNOSTIC_ROOT_SOURCE_GATE.json',
 'reviews/PARENT_WORLD_DIAGNOSTIC_ROOT_RESULT_REVIEW.json','reviews/LATENT_POOL_LATEST_ROOT_STATE.json',
 'model_execution/ENGINEERING_REVIEW_LEDGER.json',
 'reviews/latent_pool_cold_reporting_recovery/recover.py',
 'model_dream/parent_world_causal_diagnostic/source.py',
 'model_dream/parent_world_causal_diagnostic/INDEPENDENT_ACTUAL_REVIEW.json',
 'model_dream/parent_world_causal_diagnostic/CROSS_MOMENT_STATIC_REVIEW.json',
 'model_dream/parent_world_causal_diagnostic/actual_caller/run.py',
 'model_dream/parent_world_causal_diagnostic/actual_caller/io_boundary.py',
 'model_dream/parent_world_causal_diagnostic/actual_caller/test_generated_io.py',
 'model_dream/parent_world_causal_diagnostic/actual_caller/GENERATED_IO_REPORT.json',
 'model_dream/parent_world_causal_diagnostic/actual_caller/AGGREGATE_REPORT.json',
 'model_dream/parent_world_causal_diagnostic/actual_caller/DECODE_RECEIPT.json',
 'model_dream/parent_world_causal_diagnostic/actual_caller/COMPLETE.json']
for n in ('source.py','protocol.json'):
 selected.append('model_dream/frozen_latent_pool_4625761bb856/'+n)
for n in ('run.py','main.py','resource_guard.py','cold_attempts.py','execution_mutex.py'):
 selected.append('model_dream/frozen_latent_pool_4625761bb856/adapter/'+n)
p=R/'PUBLICATION_APPROVED_SOURCE_FILES.json'
items=json.loads(p.read_text(encoding='utf-8'))
by={x['path']:x for x in items}
for rel in selected:
 f=R/rel
 if not f.is_file():raise RuntimeError('Missing reviewed evidence '+rel)
 if len(f.read_bytes())>350000:raise RuntimeError('Not concise '+rel)
 if f.suffix=='.json':publication.check_json(json.loads(f.read_text(encoding='utf-8-sig')))
 by[rel]=dict(path=rel,sha256=sha(f))
p.write_text(json.dumps(list(by.values()),ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps(dict(reviewed_paths=len(selected),total_approved=len(by),private_arrays_models_added=False)))
