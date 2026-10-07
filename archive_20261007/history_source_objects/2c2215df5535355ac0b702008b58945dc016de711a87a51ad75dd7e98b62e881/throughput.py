"""Measure real CUDA update throughput at 1/2/4/6 concurrent workers.

These are discarded engineering updates, not validation or candidate training.
No query labels are opened. Benchmark weights/optimizer state never enter study.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
import torch
from engine import Continuation,configure,sha,write

def child(packet,out):
    configure();p=torch.load(packet,map_location='cpu',weights_only=False);p['_input_sha256']=sha(packet)
    m=Continuation(p,'cuda')
    # CUDA context creation is excluded from the timed sustained update section.
    for _ in range(4):m.update('physical_mae')
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.monotonic()
    for _ in range(64):m.update('physical_mae')
    torch.cuda.synchronize()
    write(out,dict(updates=64,elapsed_seconds=time.monotonic()-start,
        peak_allocated_MiB=torch.cuda.max_memory_allocated()/1024**2,
        weights_discarded=True,query_truth_opened=False))

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--packet',required=True);parser.add_argument('--out',required=True);parser.add_argument('--child',action='store_true')
    a=parser.parse_args()
    if a.child:return child(a.packet,a.out)
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);rows=[]
    for count in [1,2,4,6]:
        start=time.monotonic();process=[]
        for k in range(count):
            f=out/f'workers{count}_{k}.json'
            process.append((subprocess.Popen([sys.executable,'-B',__file__,'--packet',a.packet,'--out',str(f),'--child']),f))
        for proc,f in process:
            if proc.wait()!=0:raise RuntimeError('Throughput fixture failed')
        duration=time.monotonic()-start
        fixture=[json.loads(f.read_text()) for _,f in process]
        # Throughput includes startup conservatively; long segments amortize this.
        row=dict(workers=count,actual_updates=64*count,wall_seconds=duration,
            actual_updates_per_second=64*count/duration,fixture=fixture)
        rows.append(row);write(out/'MEASUREMENTS.json',rows);print(row,flush=True)
    best=max(rows,key=lambda r:r['actual_updates_per_second'])
    # Select the highest measured throughput; allocation is not model tuning.
    write(out/'SELECTED.json',dict(selected_workers=best['workers'],measurements=rows,
        all_probe_weights_discarded=True,score_reward_used=False))

if __name__=='__main__':main()
