"""Bind actual engineering/replay evidence before the first GPU study launch."""
import hashlib
import json
import subprocess
import sys
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
from remote import SSH_OPTIONS,HOST
ROOT=Path(__file__).resolve().parent
PY='/home/ubuntu/ai_gt_gpu_20261003_venv/bin/python'
RROOT='/home/ubuntu/ai_gt_gpu_20261003/study_v1'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def remote(script):
    r=subprocess.run(['ssh',*SSH_OPTIONS,HOST,PY+' -'],input=script.encode(),capture_output=True,timeout=120)
    if r.returncode:raise RuntimeError(r.stderr.decode('utf-8','replace'))
    return json.loads(r.stdout)
def main():
    assert not (ROOT/'FREEZE.json').exists()
    sys.path.insert(0,str(ROOT/'source'));from policy import select
    mode='baseline_anchor_guarded'
    def points(scores,se=.005):return [dict(step=s,score=v,paired_se=se) for s,v in zip([0,500,1000,2000],scores)]
    assert select(points([95,96,96.2,96.1]),95,.1,mode=mode)['action']=='continue'
    assert select(points([96,95.7,95.6,95.5]),96,.1,mode=mode)['action']=='stop'
    assert select(points([96,95.98,95.97,95.96],.1),96,.1,mode=mode)['action']=='continue'
    assert select(points([96,96.1,96.2,96.3]),96,.1,mode=mode)['action']=='continue'
    h=json.loads((ROOT/'HISTORY_POLICY_SELECTION.json').read_text());assert h['selected_policy']==mode and h['correction_accepted']
    assert h['selected_policy_source_sha256']==sha(ROOT/'source/policy.py')
    # Upload only tested final program sources, never local metric truth.
    hashes={p.name:sha(p) for p in sorted((ROOT/'source').glob('*.py'))}
    for name in hashes:
        subprocess.run(['scp',*SSH_OPTIONS,str(ROOT/'source'/name),HOST+':'+RROOT+'/source/'+name],check=True,capture_output=True,timeout=90)
    script=f'''import json,hashlib,pathlib
root=pathlib.Path({RROOT!r})
data={{'source_hashes':{{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (root/'source').glob('*.py')}},
'contracts':[json.loads((root/name/'CONTRACTS.json').read_text()) for name in ['contracts_v2','contracts_f1','contracts_f2']],
'throughput':json.loads((root/'throughput/SELECTED.json').read_text())}}
assert not (root/'metric_only').exists()
print(json.dumps(data))
'''
    verified=remote(script);assert verified['source_hashes']==hashes
    assert all(v['passed'] for v in verified['contracts'])
    assert verified['throughput']['selected_workers']==6
    write(ROOT/'GPU_MIGRATION_AND_THROUGHPUT_GATE.json',verified)
    packets=json.loads((ROOT/'input_packets/PACKETS.json').read_text())
    if isinstance(packets,dict):packets=packets['entries']
    for p in packets:assert sha(ROOT/'input_packets'/p['file'])==p['sha256']
    repair=dict(before_any_scientific_GPU_candidate_training=True,
        optimizer_repair='Deep clone all optimizer state on initial/resumed loads; PyTorch load retained the CPU scalar step by reference, causing fixture instances to increment the shared parent.',
        earlier_actual_diagnostic='/home/ubuntu/ai_gt_gpu_20261003/study_v1/contracts/log_mse_RESUME_DIAGNOSTIC.json',
        source_packet_or_original_archive_modified=False,
        strict_split_resume_complete_state_exact_after_repair=True,
        rejected_policy_receipts=[p.name for p in ROOT.glob('HISTORY_POLICY_SELECTION.*.json')],
        controller_identity_remote_helper_uses_venv_psutil=True,
        discarded_benchmark_updates_not_candidates=True)
    write(ROOT/'PRE_FREEZE_REPAIRS.json',repair)
    freeze=dict(frozen_at_utc=datetime.now(timezone.utc).isoformat(),
        phase='GPU_episode_risk_v1',source_hashes=hashes,driver_sha256=sha(ROOT/'driver.py'),
        packets=packets,remote_root=RROOT,remote_python=PY,max_workers=6,
        selected_policy=mode,history_policy_selection_sha256=sha(ROOT/'HISTORY_POLICY_SELECTION.json'),
        fixed_risks=['log_mse','physical_mae'],initial_saved_step=6000,
        observation_grace_new_updates=2000,additional_checkpoints=[0,500,1000,2000,4000,6000],
        total_new_update_administrative_cap_per_chain=6000,
        worker_access_to_query_truth=False,local_metric_process_reads_own_inner_only=True,
        original689_closed=True,official_score_not_fit_reward=True,
        archived_outer_results_previously_seen=True,reused_development_views=True,
        independent_training_noise_calibrated=False,complete_DreamRSI_RRSI=False,
        new_architecture_claimed=False,source_models_local_officialFIT_training_only=True,
        fixed_controller_wallclock_cap_hours=4,
        GPU_same_device_resume_exact_tested=True,CPU_GPU_byteexact_claimed=False,
        policy_scope='History-selected bounded learner predicts priority and stops cumulative paired-inner degradation; directions remain supplied, arbitrary policy-code generation is not implemented',
        GPU_gate_sha256=sha(ROOT/'GPU_MIGRATION_AND_THROUGHPUT_GATE.json'))
    write(ROOT/'FREEZE.json',freeze)
    print(dict(frozen=True,workers=6,packets=len(packets),policy=mode,source_files=len(hashes)))
if __name__=='__main__':main()
