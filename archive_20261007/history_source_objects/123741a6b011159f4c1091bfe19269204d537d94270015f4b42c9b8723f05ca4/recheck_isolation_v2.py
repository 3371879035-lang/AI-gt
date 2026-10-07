"""Recheck only strengthened isolation; preserve original complete model gate."""
from datetime import datetime,timezone
import json
from pathlib import Path
import torch
import engineering_gate as gate
from check_isolation import check_isolation


def main():
    here=Path(__file__).resolve().parent
    output=here/'ENGINEERING_GATE_CPU_v2.json'
    if output.exists() or (here/'ISOLATION_RECHECK_PID_v2.json').exists():
        raise FileExistsError('Do not overwrite engineering evidence')
    identity=gate.cpu_resource_guard()
    src=gate.sources()
    prior=gate.read_json(here/'ENGINEERING_GATE_CPU.json')
    hashes=dict(entry=gate.base.sha(__file__), checker=gate.base.sha(here/'check_isolation.py'),
                prior_gate=gate.base.sha(here/'ENGINEERING_GATE_CPU.json'),
                prior_entry=gate.base.sha(here/'engineering_gate.py'))
    if prior['source_hashes']!=src or prior['gate_entry_sha256']!=hashes['prior_entry']:
        raise RuntimeError('Already-completed model/resume/source evidence changed')
    gate.base.write(here/'ISOLATION_RECHECK_PID_v2.json',dict(identity=identity,
                    source_hashes=src,before_execution_hashes=hashes,
                    started_at_utc=datetime.now(timezone.utc).isoformat(), fixed_engineering_updates=8))
    counts=dict(actual_AdamW_calls=0,actual_backward_calls=0)
    old_step,old_backward=torch.optim.AdamW.step,torch.autograd.backward
    def step(*a,**k):
        value=old_step(*a,**k)
        counts['actual_AdamW_calls']+=1
        return value
    def backward(*a,**k):
        value=old_backward(*a,**k)
        counts['actual_backward_calls']+=1
        return value
    torch.optim.AdamW.step,torch.autograd.backward=step,backward
    try:
        isolation=check_isolation(gate.load_packet('repeat_f0_inner'),gate.FreshSAM,src)
        assert counts==dict(actual_AdamW_calls=8,actual_backward_calls=16)
        assert gate.sources()==src and gate.base.sha(here/'check_isolation.py')==hashes['checker']
        assert gate.base.sha(__file__)==hashes['entry']
        assert gate.base.sha(here/'ENGINEERING_GATE_CPU.json')==hashes['prior_gate']
        result=dict(schema='cold_SAM_CPU_actual_packet_engineering_composite_v2',passed=True,
                    completed_at_utc=datetime.now(timezone.utc).isoformat(),identity=identity,
                    source_hashes=src, source_hashes_written_before_execution=True,
                    old_component_receipt=str(here/'ENGINEERING_GATE_CPU.json'),
                    old_component_receipt_sha256=hashes['prior_gate'],
                    old_isolation_checker_sha256=prior['isolation_entry_sha256'],
                    final_isolation_checker_sha256=hashes['checker'],
                    final_isolation_recheck_entry_sha256=hashes['entry'],
                    prior_Torch_model_optimizer_RNG_and_six_decoder_gate_reused_without_reexecution=True,
                    final_isolation_checker=isolation, recheck_actual_call_counts=counts,
                    all_actual_engineering_counts=dict(actual_AdamW_calls=46,actual_backward_calls=87),
                    research_training_updates=0,GPU_used=False,query_truth_read=False,score_computed=False,
                    prior_receipt_and_original_frozen_sources_preserved=True,
                    actual_optimization_backend='CPU FP64 existing Dpython single thread below normal',
                    full_research_worker_controller_CUDA_gate_and_launch_still_unimplemented=True,
                    correction='Independent reviewer strengthened counterfactual immutability after the first successful gate. '
                               'Only the changed isolation checker was rerun; original recorded checks are not claimed to bind new checker bytes.',
                    limitations=prior['limitations'])
        gate.base.write(output,result)
        print(json.dumps(dict(passed=True,receipt=str(output),sha256=gate.base.sha(output),
                              actual_engineering_total=result['all_actual_engineering_counts'],research_training_updates=0),ensure_ascii=False))
    except BaseException as error:
        gate.base.write(here/'ISOLATION_RECHECK_FAILED_v2.json',dict(passed=False,error=repr(error),actual_call_counts=counts,
                        source_hashes=src,hashes=hashes,identity=identity,GPU_used=False,research_training_updates=0))
        raise
    finally:
        torch.optim.AdamW.step,torch.autograd.backward=old_step,old_backward


if __name__=='__main__':
    main()
