"""An immutable GPU segment; no access to any query/outer label files."""
import argparse
import os
import socket
import time
import traceback
from pathlib import Path
import numpy as np
import psutil
import torch
from engine import Continuation,configure,sha,write

def main():
    arg=argparse.ArgumentParser();arg.add_argument('--job',required=True);a=arg.parse_args()
    import json
    j=json.loads(Path(a.job).read_text());out=Path(j['out'])
    out.mkdir(parents=True,exist_ok=True)
    if (out/'RESULT.json').exists() or (out/'FAILED.json').exists():raise RuntimeError('Recorded segment not repeatable')
    fd=os.open(out/'RUN.lock',os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd)
    me=psutil.Process(os.getpid())
    write(out/'DRIVER.json',dict(pid=me.pid,created=me.create_time(),exe=me.exe(),cmdline=me.cmdline()))
    started=time.monotonic()
    try:
        configure()
        for name,h in j['source_hashes'].items():assert sha(Path(__file__).parent/name)==h
        assert sha(j['packet'])==j['packet_sha256']
        p=torch.load(j['packet'],map_location='cpu',weights_only=False);p['_input_sha256']=j['packet_sha256']
        r=None
        if j.get('parent'):
            assert sha(j['parent'])==j['parent_sha256']
            r=torch.load(j['parent'],map_location='cpu',weights_only=False)
        # No worker network calls after legal data and CUDA startup.
        def blocked(*args,**kwargs):raise RuntimeError('Training worker network prohibited')
        socket.socket.connect=blocked;socket.create_connection=blocked
        m=Continuation(p,'cuda',r)
        assert m.steps<j['target_steps']
        if m.steps==0:
            np.savez_compressed(out/'initial_prediction.npz',prediction=m.predict(),query_ids=np.array(p['query_ids']))
        torch.cuda.reset_peak_memory_stats()
        for step in range(m.steps+1,j['target_steps']+1):
            m.update(j['risk'])
            if step%100==0 or step==j['target_steps']:
                m.save(out/'recovery.pt')
                write(out/'PROGRESS.json',dict(id=j['id'],steps=step,latest_fit_episode=m.trace[-1],
                    elapsed_seconds=time.monotonic()-started,CUDA_memory_MiB=torch.cuda.max_memory_allocated()/1024**2))
            if step in j['prediction_points']:
                path=out/f'step{step:05d}.pt';m.save(path)
                np.savez_compressed(out/f'prediction{step:05d}.npz',prediction=m.predict(),query_ids=np.array(p['query_ids']))
                print(j['id'],step,'completed',flush=True)
        final=out/f'step{m.steps:05d}.pt'
        assert final.exists()
        write(out/'STAGES.json',m.trace)
        write(out/'RESULT.json',dict(id=j['id'],risk=j['risk'],scope=p['scope'],completed_steps=m.steps,
            source_step=p['source_step'],checkpoint=str(final),checkpoint_sha256=sha(final),
            packet_sha256=j['packet_sha256'],source_hashes=j['source_hashes'],
            prediction_sha256=sha(out/f'prediction{m.steps:05d}.npz'),
            parameter_sha256=m.state()['model_sha256'],query_truth_physically_absent=True,
            complete_optimizer_and_CPU_CUDA_RNG_saved=True,original_reference_archive_modified=False,
            elapsed_seconds=time.monotonic()-started,peak_CUDA_MiB=torch.cuda.max_memory_allocated()/1024**2))
    except Exception:
        write(out/'FAILED.json',dict(id=j['id'],traceback=traceback.format_exc()))
        raise
    finally:(out/'RUN.lock').unlink(missing_ok=True)

if __name__=='__main__':main()
