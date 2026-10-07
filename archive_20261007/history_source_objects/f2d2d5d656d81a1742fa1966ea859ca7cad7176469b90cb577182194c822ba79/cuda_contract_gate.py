"""Nine actual AdamW engineering steps, one literal-math backward, no research."""
from __future__ import annotations
import argparse
from pathlib import Path
import time
import torch
from source.packet_contract import sha,tree_hash,require,write_new,validate_packet,METHODS
from source.engine import FreshTraining,configure
from research_worker import validate_capsule,own_identity

def main():
    p=argparse.ArgumentParser();p.add_argument('--capsule',required=True);p.add_argument('--output',required=True)
    p.add_argument('--execute-engineering-gate',action='store_true');a=p.parse_args()
    require(a.execute_engineering_gate,'Explicit reviewed engineering gate invocation')
    capsule=Path(a.capsule).resolve();output=Path(a.output).resolve()
    require(not output.exists() and not output.is_relative_to(capsule),'New engineering gate output outside capsule')
    m,manifest_sha=validate_capsule(capsule)
    require(Path(__file__).resolve()==capsule/'cuda_contract_gate.py','Frozen private gate source')
    write_new(output.with_name(output.stem+'_IDENTITY.json'),{'identity':own_identity(),
                'worker_source_hashes':m['source_hashes'],'engineering_updates_planned':9,'research_updates':0})
    configure(2);require(torch.cuda.is_available(),'CUDA gate requires CUDA')
    torch.cuda.set_device(0)
    packet=torch.load(capsule/'input_packet.pt',map_location='cpu',weights_only=False);validate_packet(packet)
    # FIT-only three-update continuous/restore checks; query inference has no truth.
    counts={'AdamW_updates':0,'backward_calls':0};original_step=torch.optim.AdamW.step;original_backward=torch.Tensor.backward
    def step(self,*args,**kwargs):
        result=original_step(self,*args,**kwargs);counts['AdamW_updates']+=1;return result
    def backward(self,*args,**kwargs):
        result=original_backward(self,*args,**kwargs);counts['backward_calls']+=1;return result
    torch.optim.AdamW.step=step;torch.Tensor.backward=backward
    start=time.perf_counter();records=[];initial={}
    try:
        for method in METHODS:
            model=FreshTraining(packet,method,seed=m['plan']['seed'],device='cuda:0',packet_sha256=m['packet']['sha256'],source_hashes=m['source_hashes'])
            initial[method]=model.initial_parameter_sha256
            torch.cuda.synchronize(); t=time.perf_counter()
            model.update();middle=model.state(); model.update();continuous=model.state()
            torch.cuda.synchronize(); sec=(time.perf_counter()-t)/2
            restored=FreshTraining(packet,method,seed=m['plan']['seed'],device='cuda:0',packet_sha256=m['packet']['sha256'],source_hashes=m['source_hashes'],resume=middle)
            require(tree_hash(restored.state())==tree_hash(middle),'CUDA full restore exact')
            restored.update();require(tree_hash(restored.state())==tree_hash(continuous),'CUDA continuous/restore byteexact')
            before=tree_hash(restored.state());pred=restored.predict()
            reverse=restored.predict(packet['query_x22'].flip(0)).flip(0)
            single=torch.cat([restored.predict(packet['query_x22'][i:i+1]) for i in range(min(8,len(pred)))])
            require(torch.allclose(pred,reverse,rtol=2e-5,atol=2e-6),'CUDA permutation')
            require(torch.allclose(pred[:len(single)],single,rtol=2e-5,atol=2e-6),'CUDA bounded singleton')
            require(tree_hash(restored.state())==before,'CUDA inference full state unchanged')
            records.append({'method':method,'continuous_resume_byteexact':True,'mean_engineering_seconds_per_update':sec,
                            'query_decoder_permutation_and_8singleton_passed':True,'encoder_dtype':'torch.float32',
                            'physical_label_reduction_dtype':'torch.float64','initial_parameter_sha256':initial[method]})
        require(initial['nca_full']==initial['nca_sns50'],'CUDA paired fresh initial parameters')
        require(counts=={'AdamW_updates':9,'backward_calls':9},'Gate actual fixed engineering accounting')
        write_new(output,{'schema':'model_dream_cuda_contract_gate_v1','passed':True,'worker_source_hashes':m['source_hashes'],
            'capsule_manifest_sha256':manifest_sha,'packet_sha256':m['packet']['sha256'],'scope':m['scope'],
            'methods':records,'actual_engineering_AdamW_updates':9,'actual_backward_calls':9,'research_updates':0,
            'max_allocated_cuda_bytes':torch.cuda.max_memory_allocated(),'elapsed_seconds':time.perf_counter()-start,
            'torch_version':torch.__version__,'query_truth_read':False,'throughput_estimate_is_short_engineering_sample':True})
    except BaseException as e:
        write_new(output.with_name(output.stem+'_FAILED.json'),{'passed':False,'error':str(e),**counts,'research_updates':0,'automatic_retry':False})
        raise
    finally:
        torch.optim.AdamW.step=original_step;torch.Tensor.backward=original_backward

if __name__=='__main__':main()
