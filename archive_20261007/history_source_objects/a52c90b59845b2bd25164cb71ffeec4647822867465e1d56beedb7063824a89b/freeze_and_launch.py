"""One explicit approved GPU study launch, with immutable hash bindings."""
import json
import sys
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from remote import run
sys.path.insert(0,str(ROOT/'source'))
from engine import write,sha,CONFIG

def main():
    if (ROOT/'FREEZE.json').exists() or (ROOT/'DRIVER.json').exists():
        raise RuntimeError('Already recorded study; no second launch')
    passed=json.loads((ROOT/'PREFLIGHT_COMPLETED.json').read_text())
    contracts=json.loads((ROOT/'CONTRACTS_CUDA.json').read_text())
    bench=json.loads((ROOT/'THROUGHPUT.json').read_text())
    packets=json.loads((ROOT/'PACKETS.json').read_text())['entries']
    hashes={n:sha(ROOT/'source'/n) for n in contracts['source_hashes']}
    assert hashes==contracts['source_hashes']==passed['source_hashes']
    assert contracts['passed'] and contracts['all_nine_contracts_passed'] and contracts['all_three_actual_folds']
    assert contracts['seed_base']==263003 and contracts['config']==CONFIG
    assert {e['sha256'] for e in packets}==set(contracts['packet_sha256s'])
    for e in packets:assert sha(ROOT/'input_packets'/e['file'])==e['sha256']
    assert passed['math_gate_sha256']==sha(ROOT/'MODEL_GATE_cuda.json')
    assert passed['contracts_sha256']==sha(ROOT/'CONTRACTS_CUDA.json')
    eight=next(r for r in bench['levels'] if r['workers']==8)
    six=next(r for r in bench['levels'] if r['workers']==6)
    assert eight['all_passed'] and eight['steady_aggregate_updates_per_second']>six['steady_aggregate_updates_per_second']
    resource=dict(chosen_workers=8,threads_per_worker=2,maximum_CPU_threads=16,
        original_benchmark_recommendation=bench['selected_workers'],
        reason='User requests maximum useful GPU use;8 measured38.34 versus6 measured35.53updates/sec,99percent peak GPU in both; actual arm ratios differ, so gain is not a scientific model result',
        benchmark_SHA256=sha(ROOT/'THROUGHPUT.json'),model_formula_or_budget_changed=False,
        max_concurrency_is_not_model_capacity=True,other_processes_killed=False)
    write(ROOT/'SCHEDULER_RESOURCE_DECISION.json',resource)
    freeze=dict(created_at_utc=datetime.now(timezone.utc).isoformat(),schema='conditional_energy_v2_freeze',
        source_hashes=hashes,controller_sha256=sha(ROOT/'controller.py'),
        policy_sha256=sha(ROOT/'source/policy.py'),transport_sha256=sha(ROOT.parent/'remote.py'),
        packets=packets,math_gate_sha256=sha(ROOT/'MODEL_GATE_cuda.json'),
        contracts_gate_sha256=sha(ROOT/'CONTRACTS_CUDA.json'),max_workers=8,threads_per_worker=2,
        arms=['transformer_mae','picnn_gap','picnn_implicit_mae'],seed_base=263003,
        cold_budget_each=20000,cold_chain_count=9,total_declared_actual_updates=180000,
        checkpoint_points=[0,500,2000,6000,12000,20000],query_truth_only_local_metric=True,
        raw_dual_origin=True,legacy_teacher_or_weights_used=False,source_initialized_from_scratch=True,
        exact_same_FIT_strong_control_missing=True,promotion_permitted=False,
        no_full_DreamRSI_claim=True,learned_priority_from_actual_feedback=True,
        independent_training_noise_calibrated=False,
        completion_requires_independent_decoder_audit_and_root_curves=True)
    remote_manifest={**hashes}
    run('python3 -',f'''import pathlib,hashlib,json,os
root=pathlib.Path('/home/ubuntu/ai_gt_gpu_20261003/study_energy_v2')
assert {{n:hashlib.sha256((root/'source'/n).read_bytes()).hexdigest() for n in {list(hashes)!r}}}=={hashes!r}
for name in {list(hashes)!r}:os.chmod(root/'source'/name,0o444)
print(json.dumps(dict(remote_training_source_verified_and_readonly=True)))
''')
    write(ROOT/'FREEZE.json',freeze)
    print(json.dumps(dict(frozen=True,freeze_sha256=sha(ROOT/'FREEZE.json'),max_workers=8,total_updates=180000)))

if __name__=='__main__':main()
