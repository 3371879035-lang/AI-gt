"""Necessary actual-state CUDA migration, isolation and resume checks."""
import argparse
import copy
import time
from pathlib import Path
import numpy as np
import torch
from engine import Continuation,configure,sha,write,tensor_hash,cpu_tree

def tree_equal(a,b):
    if torch.is_tensor(a):return torch.equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(tree_equal(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):return len(a)==len(b) and all(tree_equal(x,y) for x,y in zip(a,b))
    if isinstance(a,np.ndarray):return np.array_equal(a,b)
    return a==b

def differences(a,b,path=''):
    if torch.is_tensor(a):
        return [] if torch.equal(a,b) else [dict(path=path,shape=list(a.shape),dtype=str(a.dtype),other_dtype=str(b.dtype),max_difference=float((a.double()-b.double()).abs().max()))]
    if isinstance(a,dict):return sum((differences(a[k],b[k],path+'/'+str(k)) for k in a),[])
    if isinstance(a,(list,tuple)):return sum((differences(x,y,path+'/'+str(k)) for k,(x,y) in enumerate(zip(a,b))),[])
    if isinstance(a,np.ndarray):return [] if np.array_equal(a,b) else [dict(path=path)]
    return [] if a==b else [dict(path=path,a=a,b=b)]

def main():
    a=argparse.ArgumentParser();a.add_argument('--packet',required=True);a.add_argument('--output',required=True);args=a.parse_args()
    configure();assert torch.cuda.is_available()
    p=torch.load(args.packet,map_location='cpu',weights_only=False);p['_input_sha256']=sha(args.packet)
    original_optimizer=cpu_tree(p['optimizer_state'])
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    records={};t0=time.monotonic()
    cpu=Continuation(p,'cpu');gpu=Continuation(p,'cuda')
    # Both restore the actual trained network, sampler and complete optimizer.
    assert tensor_hash(cpu.net.state_dict())==tensor_hash(gpu.net.state_dict())
    ac,tc,t,ix,s=cpu.episode();ag,tg,tg_index,gix,gs=gpu.episode()
    assert np.array_equal(ix,gix) and t==tg_index and s==gs
    cpu.net.eval();gpu.net.eval()
    pc=cpu.net(*ac);pg=gpu.net(*ag)
    records['prediction_max_normalized_error']=float((pc-pg.cpu()).abs().max())
    assert torch.allclose(pc,pg.cpu(),atol=3e-5,rtol=3e-5)
    for risk in ['log_mse','physical_mae']:
        cpu.opt.zero_grad(set_to_none=True);gpu.opt.zero_grad(set_to_none=True)
        lc=cpu.objective(cpu.net(*ac),tc,t,risk);lg=gpu.objective(gpu.net(*ag),tg,t,risk)
        lc.backward();lg.backward()
        gc=torch.cat([v.grad.flatten() for v in cpu.net.parameters() if v.grad is not None])
        gg=torch.cat([v.grad.flatten().cpu() for v in gpu.net.parameters() if v.grad is not None])
        relative=float((gc-gg).norm()/gc.norm().clamp_min(1e-12))
        assert relative<5e-3,(risk,relative)
        assert abs(float(lc)-float(lg))<1e-5+1e-4*abs(float(lc))
        records[risk+'_gradient_relative_error']=relative
        records[risk+'_loss_error']=abs(float(lc)-float(lg))
    # A true label-bearing support response; query groups do not affect each other.
    gpu.opt.zero_grad(set_to_none=True)
    label=ag[2].detach().clone().requires_grad_(True)
    changed=list(ag);changed[2]=label
    g=torch.autograd.grad(gpu.net(*changed).sum(),label)[0]
    assert torch.isfinite(g).all() and float(g.abs().sum())>0
    records['support_label_gradient_l1']=float(g.abs().sum())
    with torch.no_grad():
        one=list(ag);one[3]=ag[3][:,:1];one[4]=ag[4][:,:1]
        singleton=gpu.net(*one)
    assert torch.allclose(pg[:,:1],singleton,atol=3e-5,rtol=3e-5)
    records['query_singleton_error']=float((pg[:,:1]-singleton).abs().max())
    # The GPU trajectory must survive serializing both optimizer moments/RNG.
    for risk in ['log_mse','physical_mae']:
        full=Continuation(p,'cuda')
        for _ in range(4):full.update(risk)
        state_full=full.state()
        split=Continuation(p,'cuda')
        for _ in range(2):split.update(risk)
        f=out/(risk+'_resume.pt');split.save(f)
        rest=Continuation(p,'cuda',torch.load(f,map_location='cpu',weights_only=False))
        assert tree_equal(split.state(),rest.state()),'Zero-update restore complete state'
        for _ in range(2):rest.update(risk)
        resumed=rest.state()
        if not tree_equal(state_full,resumed):
            diff=differences(state_full,resumed)
            write(out/(risk+'_RESUME_DIAGNOSTIC.json'),dict(differences=diff))
            raise AssertionError('GPU split-resume full state: '+str(diff[:8]))
        pred=rest.predict(chunk=32)
        f2=out/(risk+'_saved.pt');rest.save(f2)
        loaded=Continuation(p,'cuda',torch.load(f2,map_location='cpu',weights_only=False))
        assert np.array_equal(pred,loaded.predict(chunk=32)),'Same GPU saved inference'
        grouped=loaded.predict(chunk=73)
        assert np.allclose(pred,grouped,atol=.02,rtol=2e-5),'query grouping'
        records[risk+'_split_resume_state_exact']=True
        records[risk+'_zero_update_restore_exact']=True
        records[risk+'_saved_inference_exact']=True
        records[risk+'_querygroup_relative_error']=float(np.max(np.abs(pred-grouped)/pred))
    timer=Continuation(p,'cuda')
    torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.monotonic()
    for _ in range(32):timer.update('physical_mae')
    assert tree_equal(original_optimizer,p['optimizer_state']),'Immutable parent optimizer'
    torch.cuda.synchronize()
    records.update(actual_32_updates_seconds=time.monotonic()-start,
        peak_allocated_MiB=torch.cuda.max_memory_allocated()/1024**2,
        CUDA_device=torch.cuda.get_device_name(0),torch_version=torch.__version__,
        CUDA_runtime=torch.version.cuda,total_seconds=time.monotonic()-t0,
        source_packet_sha256=p['_input_sha256'],query_truth_physically_absent=True,
        original_optimizer_restored=True,original_sampler_states_restored=True,
        CPU_GPU_byteexact_trajectory_claimed=False,passed=True)
    write(out/'CONTRACTS.json',records)
    print(records,flush=True)

if __name__=='__main__':main()
