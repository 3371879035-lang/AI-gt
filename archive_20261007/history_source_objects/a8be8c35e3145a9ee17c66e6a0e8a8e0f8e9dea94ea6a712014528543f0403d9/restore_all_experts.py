"""Independent single-thread workers; fixed archived epochs, no search."""
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
import subprocess,sys,argparse

def main():
    a=argparse.ArgumentParser();a.add_argument('--data',required=True);a.add_argument('--workers',type=int,default=3);a.add_argument('--seeds',nargs='+',type=int,required=True);a.add_argument('--model-dir',type=Path);args=a.parse_args()
    root=Path(__file__).resolve().parent
    def fit(seed):
        command=[sys.executable,'-X','utf8','-B',str(root/'restore_expert.py'),'--seed',str(seed),'--data',args.data]
        if args.model_dir:command+=['--model-dir',str(args.model_dir)]
        r=subprocess.run(command,text=True,capture_output=True)
        print(r.stdout.strip(),flush=True)
        if r.returncode:raise RuntimeError(f'seed {seed}: {r.stderr}')
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(fit,s) for s in args.seeds]
        for f in as_completed(futures):f.result()

if __name__=='__main__':main()
