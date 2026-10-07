"""FIT-only engineering throughput probes; states discarded, no query reward."""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'source'))
import torch
import psutil
from engine import FreshTraining, configure, sha, write, ARMS


def child(args):
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    me=psutil.Process();write(out/'DRIVER.json',dict(pid=me.pid,created=me.create_time(),exe=me.exe(),cmdline=me.cmdline()))
    configure(2)
    p=torch.load(args.packet,map_location='cpu',weights_only=True);p['_input_sha256']=sha(args.packet)
    hashes={n:sha(ROOT/'source'/n) for n in ('contracts.py','engine.py','model.py','primitive.py','worker.py')}
    train=FreshTraining(p,args.arm,seed=263003,device='cuda',source_hashes=hashes)
    for _ in range(2):train.update()
    torch.cuda.synchronize();write(out/'READY.json',dict(ready=True,arm=args.arm))
    while not Path(args.barrier).exists():time.sleep(.03)
    torch.cuda.reset_peak_memory_stats();start=time.monotonic()
    for _ in range(args.updates):train.update()
    torch.cuda.synchronize();elapsed=time.monotonic()-start
    write(out/'RESULT.json',dict(passed=True,arm=args.arm,updates=args.updates,elapsed_seconds=elapsed,
        updates_per_second=args.updates/elapsed,peak_MiB=torch.cuda.max_memory_allocated()/1024**2,
        initialization_and_warmup_excluded=True,no_query_scores=True,candidate_state_retained=False))


def main(args):
    root=Path(args.output)
    if root.exists():raise RuntimeError('Preserve already recorded engineering benchmark')
    root.mkdir(parents=True);records=[]
    assert os.cpu_count()>=16,'CPU budget differs; independently reassess declared worker count'
    for count in args.levels:
        assert 1<=count<=8
        level=root/f'level{count}';level.mkdir();children=[];t0=time.monotonic()
        assignment=['picnn_implicit_mae'] if count==1 else [ARMS[i%3] for i in range(count)]
        for i,arm in enumerate(assignment):
            out=level/f'worker{i}';out.mkdir();log=open(out/'worker.log','wb')
            command=[sys.executable,'-B',__file__,'--child','--packet',args.packets[i%3],
                '--arm',arm,'--output',str(out),'--barrier',str(level/'GO'),'--updates',str(args.updates)]
            p=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,
                env=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',CUBLAS_WORKSPACE_CONFIG=':4096:8'))
            children.append((p,out,log))
        while not all((out/'READY.json').exists() for p,out,_ in children):
            if any(p.poll() is not None for p,_,_ in children):raise RuntimeError('A recorded benchmark child failed before barrier')
            if time.monotonic()-t0>120:raise RuntimeError('Readiness deadline; no other process killed')
            time.sleep(.1)
        start=time.monotonic();(level/'GO').write_text('engineering only\n');gpu=[]
        while any(p.poll() is None for p,_,_ in children):
            status=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,memory.used','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True)
            gpu.append(status.stdout.strip());time.sleep(.3)
        elapsed=time.monotonic()-start
        results=[]
        for p,out,log in children:
            log.close()
            assert p.returncode==0 and (out/'RESULT.json').exists(),str(out)
            results.append(json.loads((out/'RESULT.json').read_text()))
        records.append(dict(workers=count,threads_per_worker=2,arm_assignment=assignment,
            steady_aggregate_updates_per_second=count*args.updates/elapsed,
            including_startup_updates_per_second=count*args.updates/(time.monotonic()-t0),
            synchronized_batch_seconds=elapsed,children=results,aggregate_GPU_samples=gpu,
            all_passed=True,workload_mix_identical_across_levels=False))
        write(root/'PROGRESS.json',dict(levels=records))
    # Counts3/6 share identical arm ratios. Count8 includes two excess direct/gap
    # arms, so prefer6 unless8 has >=10% throughput advantage; disclose the mix.
    balanced=[r for r in records if r['workers'] in (3,6)]
    best=max(balanced or records,key=lambda r:r['steady_aggregate_updates_per_second'])
    eight=next((r for r in records if r['workers']==8),None)
    if eight and eight['steady_aggregate_updates_per_second']>=1.1*best['steady_aggregate_updates_per_second']:best=eight
    write(root/'THROUGHPUT.json',dict(passed=True,levels=records,selected_workers=best['workers'],
        selection_reason='maximum measured useful throughput with disclosed nonidentical arm ratio;8 must exceed balanced best by10%',
        threads_per_worker=2,GPU='user-authorized dedicated device0',query_truth_accessed=False,
        engineering_states_count_as_candidate_updates=False,no_other_processes_inspected=True))
    print(json.dumps(dict(selected_workers=best['workers'],levels=[dict(workers=r['workers'],updates_per_second=r['steady_aggregate_updates_per_second']) for r in records])))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--child',action='store_true');p.add_argument('--packet');p.add_argument('--packets',nargs='+');p.add_argument('--arm');p.add_argument('--output',required=True);p.add_argument('--barrier');p.add_argument('--updates',type=int,default=32);p.add_argument('--levels',type=int,nargs='+',default=[1,3,6,8]);a=p.parse_args()
    if a.child:child(a)
    else:main(a)
