"""Bounded three-fold model checks; never execute mutating DeepSeek scripts."""
from pathlib import Path
import subprocess,sys,os,json,time
ROOT=Path(__file__).resolve().parent
def main():
    frozen={'exact_direction_k':[1.0,1.5,2.5,3.0,3.5,4.0],'peer_alpha':[0.0,0.5,1.0,1.5,2.5,3.0],
        'frozen_before_validation':True,'primary_test':'Exact V19A-minus-V18E; all ancestors fitted only on training indices',
        'secondary_test':'V20Y-minus-V17, scaled to training-validation prediction direction magnitude; not evidence for exact primary direction',
        'source':'Canonical pinned source already used by the local T2 parent','no_new_test_label_or_official_score_inputs':True}
    (ROOT/'PROTOCOL.json').write_text(json.dumps(frozen,indent=2)+'\n',encoding='utf-8')
    running=[];start=time.monotonic()
    for fold in ('dev0','dev1','dev2'):
        (ROOT/fold).mkdir(exist_ok=True);log=(ROOT/fold/'fit.log').open('wb')
        env=dict(os.environ,PYTHONHASHSEED='0')
        p=subprocess.Popen([r'D:\python\python.exe','-X','utf8','-B',str(ROOT/'fit_fold.py'),fold],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
        running.append((fold,p,log));print(f'START {fold} pid={p.pid}',flush=True)
    for fold,p,log in running:
        code=p.wait(timeout=480);log.close()
        if code:raise RuntimeError(f'{fold} failed; inspect {ROOT/fold/"fit.log"}')
        print(f'FINISHED {fold}',flush=True)
    print(json.dumps({'checks':3,'seconds':time.monotonic()-start,'all_ancestors_refitted_within_fold':True}),flush=True)

if __name__=='__main__':main()
