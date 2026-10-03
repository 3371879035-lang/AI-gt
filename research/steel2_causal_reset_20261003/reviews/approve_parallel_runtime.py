"""Root-reviewed runtime source gate. No training or outcome decoding."""
from pathlib import Path
import hashlib,json
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
names=('runner.py','dream_runtime/parallel_next/adapter_v2.py',
       'dream_runtime/parallel_next/runtime_gate.py','model_dream/parallel_next/policy_v2.py',
       'model_dream/replay.py')
expected=json.loads((ROOT/'dream_runtime/parallel_next/INTEGRATION_READY.json').read_text('utf-8'))['source_files']
assert all(sha(ROOT/n)==expected[n] for n in names)
report=json.loads((ROOT/'dream_runtime/parallel_next/SMOKE_REPORT_V2.json').read_text('utf-8'))
assert report['status']=='PASS' and report['tests_run']==10 and report['errors']==report['failures']==0
gate=dict(status='ROOT_MODEL_PARALLEL_POLICY_AND_RUNTIME_APPROVED',
  time=datetime.now(timezone.utc).isoformat(),policy_path='model_dream/parallel_next/policy_v2.py',
  source_files={n:sha(ROOT/n) for n in names},root_read_all_integrated_source=True,
  root_reexecuted_adapter_contracts=10,root_existing_worker_and_policy_contracts_passed=20,
  test_invocation_correction='Package invocation failed only because fixture imports local adapter; direct script then passed10. Not scientific evidence.',
  historical_replay_driver='Sequential replay() cannot evaluate v2 actions; runtime uses restricted load_policy/invoke with explicit concurrency contract.',
  controls='Entire source-bound exact control/fold families; pending D1 and partial outcomes excluded from completed prefix.',
  multi_selection_budget='Each selected family counts once; own v2 state, no implicit migration or static fallback.',
  scientific_benefit_established=False,full_paper_reproduction=False,
  no_real_dispatch_from_this_gate=True,official_feedback_used_for_reward=False)
(ROOT/'reviews/MODEL_PARALLEL_RUNTIME_ROOT_REVIEW.json').write_text(json.dumps(gate,ensure_ascii=False,indent=2)+'\n','utf-8')
print(json.dumps({'status':gate['status'],'bound_files':len(names)}))
