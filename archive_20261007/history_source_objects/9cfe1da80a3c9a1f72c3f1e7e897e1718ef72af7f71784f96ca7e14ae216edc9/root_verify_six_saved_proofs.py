"""Root review of completed saved proofs, no training and no metric truth."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import sys
from datetime import datetime, timezone

HERE = Path(__file__).resolve().parent
TASK = Path(r'D:\AI+钢铁\research\gpu_breakthrough_20261003')
sys.path.insert(0, str(TASK))
from remote import run

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    manifest = json.loads((HERE/'FIXED_PAIRED_LOCAL_METRIC_INPUTS.json').read_text(encoding='utf-8'))
    delivery = json.loads((HERE/'COMPLETED_DELIVERY.json').read_text(encoding='utf-8'))
    result = delivery['actual_recovery_result']['receipt']
    assert sha(HERE/'FIXED_PAIRED_LOCAL_METRIC_INPUTS.json') == delivery['fixed_local_metric_inputs_sha256']
    requests = []
    for r in result['original_rho0_three_saved_audits']:
        requests.append(dict(method='rho0_doublepass', step=r['step'], path=r['receipt_path'], sha256=r['receipt_sha256']))
    for r in result['SAM_three_fresh_saved_audits']:
        requests.append(dict(method='sam_rho005', step=r['step'], path=r['path'], sha256=r['sha256']))
    assert len(requests) == 6
    script = '''import json,hashlib
from pathlib import Path
requests = REPLACEME
out=[]
for r in requests:
 p=Path(r['path'])
 assert p.is_relative_to('/home/ubuntu/ai_gt_gpu_20261003/cold_sam_f0_v1')
 b=p.read_bytes()
 assert hashlib.sha256(b).hexdigest()==r['sha256']
 out.append(dict(**r,receipt=json.loads(b)))
print(json.dumps(out))
'''.replace('REPLACEME',repr(requests))
    with contextlib.redirect_stdout(io.StringIO()):
        proofs = json.loads(run('/home/ubuntu/ai_gt_gpu_20261003_venv/bin/python -X utf8 -B -',script,timeout=30))
    for proof in proofs:
        r = proof['receipt']
        expected = next(x for x in manifest['fixed_readouts'][proof['method']] if x['step']==proof['step'])
        assert r['passed'] is True and r['optimizer_updates'] == 0 and r['query_truth_read'] is False
        assert r['checkpoint_step'] == proof['step'] and r['device'] == 'cuda:0'
        assert r['source_hashes'] == manifest['source_hashes']
        assert r['capsule_manifest_sha256'] == manifest['capsule_manifest_sha256']
        assert r['freeze_sha256'] == manifest['original_freeze_sha256']
        assert r['complete_state_sha256'] == expected['complete_state_sha256']
        assert r['prediction_array_sha256'] == expected['prediction_array_sha256']
        assert r['FIT_evaluation_sha256'] == expected['FIT_evaluation_sha256']
        assert r['FIT_evaluation_replayed_exact'] is True
        print(json.dumps(proof,ensure_ascii=False))
    assert result['SAM_actual_AdamW_updates'] == result['rho0_reused_actual_updates'] == 1000
    assert result['pair_total_actual_research_updates'] == 2000
    assert result['pair_total_actual_backward_calls'] == 4000
    assert result['rho0_rerun'] is False and result['source_capsule_freeze_packet_config_seed_unchanged'] is True
    a,b = manifest['fixed_readouts']['rho0_doublepass'][0],manifest['fixed_readouts']['sam_rho005'][0]
    for key in ('model_sha256','optimizer_sha256','prediction_sha256','FIT_evaluation_sha256','query_IDs_sha256'):
        assert a[key] == b[key]
    output = HERE/'ROOT_SIX_SAVED_PROOF_REVIEW.json'
    if output.exists():
        raise FileExistsError(output)
    review = dict(schema='root_six_saved_proof_review_v1',reviewed_at_utc=datetime.now(timezone.utc).isoformat(),
        reviewer='root',status='six_saved_proofs_live_hash_bound_and_read_before_metric_truth',
        fixed_manifest_sha256=sha(HERE/'FIXED_PAIRED_LOCAL_METRIC_INPUTS.json'),
        completion_sha256=sha(HERE/'COMPLETED_DELIVERY.json'),proofs=proofs,
        same_initial_model_optimizer_prediction_FIT_and_query_IDs=True,
        actual_pair_updates=2000,actual_pair_backwards=4000,rho0_retraining=0,
        primary_step=1000,secondary_step=500,no_best_epoch_selection=True,
        saved_state_audit_is_not_full_trajectory_retraining=True,
        original_protocol_failure_preserved_cause_unknown=True,
        quality_truth_read=False,optimizer_updates_in_this_review=0)
    output.write_text(json.dumps(review,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(output=str(output),sha256=sha(output))))

if __name__ == '__main__':
    main()
