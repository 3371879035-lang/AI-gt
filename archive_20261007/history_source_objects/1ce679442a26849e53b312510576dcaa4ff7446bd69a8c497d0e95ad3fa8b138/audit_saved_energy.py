"""Independent saved GPU decoder/FIT-risk/state audit after the finite batch.

The audit has no query truth and performs zero optimizer updates. It does not
reconstruct training trajectories, and cannot establish strong-parent gains.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import psutil
import torch
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/'source'))
from engine import FreshTraining, configure, sha, write, tree_hash, tensor_hash, CONFIG


def audit_checkpoint(packet, state, record, prediction, expected_fit, source_hashes):
    assert state['steps'] == record['step']
    assert len(state['trace']) == state['steps']
    assert state['model_sha256'] == tensor_hash(state['model'])
    assert tree_hash(state) == record['checkpoint']['complete_state_sha256']
    assert tree_hash(state['optimizer']) == record['checkpoint']['optimizer_sha256']
    assert state['source_hashes'] == source_hashes
    assert state['config'] == CONFIG and state['device_type'] == 'cuda'
    assert state['query_truth_physically_absent'] is True
    assert state['initialized_from_legacy_model'] is False
    assert state['torch_cpu_rng'].numel() and state['torch_cuda_rng'].numel()
    assert state['module_training_modes'] and state['rows_rng']
    if state['steps']:
        assert state['optimizer']['state'] and state['trace'][-1]['step'] == state['steps']
    engine = FreshTraining(packet, state['arm'], seed=state['seed'], device='cuda:0',
                           resume=state, source_hashes=source_hashes)
    before = tree_hash(engine.state())
    assert before == tree_hash(state), 'Cold reload changed the complete saved state'
    rebuilt = engine.predict()
    assert np.array_equal(prediction['query_ids'], np.asarray(packet['query_ids'], dtype=str))
    assert np.array_equal(rebuilt, prediction['prediction']), 'Saved GPU prediction is not exact'
    fit = engine.evaluate_fit()
    assert tree_hash(fit) == tree_hash(expected_fit), 'Saved FIT evaluation is not exact'
    assert tree_hash(engine.state()) == before, 'Read-only audit changed saved model/optimizer/RNG'
    return dict(step=state['steps'], saved_GPU_prediction_exact=True,
                saved_FIT_evaluation_exact=True, complete_state_reload_exact=True,
                inference_left_model_optimizer_sampler_RNG_modes_exact=True,
                stationary_decoder_finite=True, query_truth_physically_absent=True)


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--plan', required=True)
    args=parser.parse_args(); plan_path=Path(args.plan)
    plan=json.loads(plan_path.read_text()); out=ROOT/'independent_audit'
    out.mkdir(exist_ok=True)
    # Every identity is recorded by the audit itself before any model/data work.
    if (out/'AUDIT_DRIVER.json').exists(): raise RuntimeError('Existing audit preserved; no duplicate')
    fd=os.open(out/'AUDIT_RUN.lock',os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd)
    me=psutil.Process()
    write(out/'AUDIT_DRIVER.json',dict(pid=me.pid,created=me.create_time(),exe=me.exe(),
        cmdline=me.cmdline(),source_sha256=sha(__file__),plan_sha256=sha(plan_path)))
    rows=[]; start=time.monotonic()
    try:
        assert plan['schema']=='conditional_energy_saved_audit_v1'
        assert plan['audit_source_sha256']==sha(__file__)
        assert plan['all_training_workers_completed_or_terminal'] is True
        configure(2);torch.cuda.set_device(0);torch.cuda.init()
        for name,h in plan['source_hashes'].items(): assert sha(ROOT/'source'/name)==h
        for item in plan['segments']:
            folder=Path(item['out']); result_path=folder/'RESULT.json'
            assert sha(result_path)==item['result_sha256']
            result=json.loads(result_path.read_text())
            job_path=ROOT/'jobs'/f"{result['id']}.json"
            assert sha(job_path)==result['job_sha256']==item['job_sha256']
            job=json.loads(job_path.read_text())
            assert result['source_hashes']==plan['source_hashes']==job['source_hashes']
            assert sha(job['packet'])==result['packet_sha256']==job['packet_sha256']
            for field in ('math_gate','contracts_gate'):
                assert sha(job[field])==result[field+'_sha256']==job[field+'_sha256']
            packet=torch.load(job['packet'],map_location='cpu',weights_only=True)
            packet['_input_sha256']=job['packet_sha256']
            assert not set(packet['fit_ids']) & set(packet['query_ids'])
            assert packet['query_truth_physically_absent'] is True
            if job.get('parent'):
                assert sha(job['parent'])==job['parent_sha256']==result['parent_sha256']
            stages=json.loads((folder/'STAGES.json').read_text())
            assert sha(folder/'STAGES.json')==result['trace_sha256']
            assert len(stages)==result['completed_steps']==result['trace_rows']
            assert result['checkpoint_records']
            for record in result['checkpoint_records']:
                step=record['step']; checkpoint=folder/f'step{step:05d}.pt'
                pred_path=folder/f'prediction{step:05d}.npz';fit_path=folder/f'FIT_EVAL{step:05d}.json'
                assert str(checkpoint)==record['checkpoint']['path']
                assert sha(checkpoint)==record['checkpoint']['sha256']
                assert sha(pred_path)==record['prediction_sha256']
                assert sha(fit_path)==record['FIT_evaluation_sha256']
                state=torch.load(checkpoint,map_location='cpu',weights_only=True)
                assert state['arm']==result['arm'] and state['scope']==result['scope']
                assert state['seed']==result['seed'] and state['trace']==stages[:step]
                with np.load(pred_path,allow_pickle=False) as saved:
                    row=audit_checkpoint(packet,state,record,saved,json.loads(fit_path.read_text()),plan['source_hashes'])
                row.update(id=result['id'],checkpoint_sha256=sha(checkpoint),
                    prediction_sha256=sha(pred_path),FIT_evaluation_sha256=sha(fit_path))
                rows.append(row)
                if step==result['completed_steps']:
                    assert sha(checkpoint)==result['checkpoint_sha256']
                    assert tree_hash(state)==result['complete_state_sha256']
                    assert tensor_hash(state['model'])==result['parameter_sha256']
                write(out/'PROGRESS.json',dict(saved_checkpoints_completed=len(rows),last=row))
        for name,h in plan['source_hashes'].items(): assert sha(ROOT/'source'/name)==h
        write(out/'AUDIT_COMPLETED.json',dict(passed=True,rows=rows,
            all_saved_checkpoints_verified=True,complete_training_trajectories_rebuilt=False,
            optimizer_updates_executed=0,query_truth_physically_absent=True,
            strong_sameFIT_control_gain_proven=False,scientific_root_review_pending=True,
            audit_source_sha256=sha(__file__),plan_sha256=sha(plan_path),
            elapsed_seconds=time.monotonic()-start))
    except Exception:
        import traceback
        write(out/'AUDIT_FAILED.json',dict(traceback=traceback.format_exc(),
              model_quality_failure=False,existing_training_artifacts_preserved=True))
        raise
    finally: (out/'AUDIT_RUN.lock').unlink(missing_ok=True)

if __name__=='__main__': main()
