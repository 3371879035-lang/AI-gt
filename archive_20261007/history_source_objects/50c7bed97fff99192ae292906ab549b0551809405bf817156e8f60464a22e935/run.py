"""Separate human-origin experiment, parallel with model-origin exploration.

Nested original selection freezes steps; final outer targets never train/select.
"""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import argparse,copy,json,hashlib,shutil,subprocess,sys,time
import numpy as np
import psutil
ROOT=Path(__file__).resolve().parent;AUTONOMOUS=ROOT.parent/'self_dream_20261001'
def write(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n','utf-8')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def worker(fold,trunk):
    import socket
    def offline(*a,**k):raise RuntimeError('Network forbidden')
    socket.socket.connect=offline;socket.create_connection=offline;socket.getaddrinfo=offline
    import architecture
    import human_model
    human_model.activate()
    from architecture import fit,Model,DEFAULT,wmape
    record=json.loads((ROOT/'PROPOSAL.json').read_text('utf-8'))
    for n,h in record['sources'].items():
        if sha(ROOT/n)!=h:raise ValueError('Human line frozen source changed')
    f=next(f for f in record['folds'] if f['fold']==fold)
    if sha(f['final_data'])!=f['final_sha256']:raise ValueError('Official fold lineage changed')
    out=ROOT/'results'/f'{fold}_{trunk}';out.mkdir()
    with np.load(f['final_data'],allow_pickle=False) as z:
        x,y,ids=z['X'].copy(),z['y'].copy(),z['ids'].copy();a,b,tr,va=[z[k].copy() for k in ('selection_train_idx','selection_valid_idx','train_idx','valid_idx')];parent=z['parent'].copy()
    g=dict(DEFAULT,trunk=trunk,context='library',interaction='pair')
    start=time.monotonic()
    selected,trace=fit(g,x[a],y[a,1],ids[a],20261001,(x[b],y[b,1],ids[b]))
    model,refit=fit(g,x[tr],y[tr,1],ids[tr],20261001,fixed_steps=trace['steps'])
    pred=model.predict(x[va],ids[va]);model.save(out/'model.pkl')
    if not np.array_equal(pred,Model.load(out/'model.pkl').predict(x[va],ids[va])):raise ValueError('Replay mismatch')
    plain=copy.deepcopy(model);plain.condition=None;meanpred=plain.predict(x[va],ids[va])
    with __import__('torch').no_grad():_,bank,_,_=model.net(model.tx,model.ta)
    singular=np.linalg.svd(bank.numpy()-bank.numpy().mean(0),compute_uv=False)
    energy=singular**2;effective_rank=float(np.exp(-np.sum((energy/energy.sum())*np.log(np.maximum(energy/energy.sum(),1e-20)))))
    gain=50*(wmape(y[va,1],parent[:,1])-wmape(y[va,1],pred))
    result={'status':'completed','proposal_owner':'Codex','fold':fold,'trunk':trunk,'graph':g,'steps':trace['steps'],
      'score_delta_vs_matched_local_T2':gain,'conditional_wmape':wmape(y[va,1],pred),'mean_readout_wmape':wmape(y[va,1],meanpred),
      'readout_control_limit':'same library-selected checkpoint, not independently epoch-selected mean control',
      'effective_function_rank_on_fit':effective_rank,'seconds':time.monotonic()-start,'local_only':True,
      'no_test_or_external_weights':True,'only_internal_selection_used_for_steps':True,'reused_development_folds':True,'exact_model_replay':True}
    np.savez_compressed(out/'predictions.npz',prediction=pred,parent=parent,valid_idx=va)
    write(out/'RESULT.json',result);write(out/'CURVES.json',{'selection':trace,'refit':refit});print(result,flush=True)

def main():
    if (ROOT/'PROPOSAL.json').exists():raise FileExistsError('Human line already frozen')
    s=json.loads((AUTONOMOUS/'SESSION.json').read_text('utf-8'))
    shutil.copy2(AUTONOMOUS/'snapshots/frozen/architecture.py',ROOT/'architecture.py')
    write(ROOT/'PROPOSAL.json',{'owner':'Codex','mechanism':'Replace shared-hidden function heads by eight independently parameterized networks with feature subsets and FIT-only conditional label readout.',
      'historical_evidence':'Previous shared-function conditional library did not exceed local T2. No claim that collapse alone is proven cause.',
      'control':'Mean readout from same frozen checkpoint; interpret epoch selection confound explicitly.',
      'sources':{n:sha(ROOT/n) for n in ['architecture.py','human_model.py','run.py']},'folds':s['folds']})
    (ROOT/'results').mkdir();(ROOT/'logs').mkdir()
    jobs=[(f['fold'],t) for f in s['folds'] for t in ['product','attention']];active={};done=[];start=time.monotonic()
    try:
        while jobs or active:
            for name,(p,h) in list(active.items()):
                if p.poll() is not None:
                    h.close();del active[name]
                    if p.returncode:raise RuntimeError('Human worker failed: '+name)
                    done.append(name)
            free=psutil.virtual_memory().available/2**30;cpu=psutil.cpu_percent(interval=.2)
            if jobs and free>4 and cpu<80 and len(active)<max(1,(psutil.cpu_count(logical=False) or 4)//2):
                fold,trunk=jobs.pop(0);name=fold+'_'+trunk;h=(ROOT/'logs'/f'{name}.log').open('w',encoding='utf-8')
                p=subprocess.Popen([sys.executable,'-X','utf8','-B',str(ROOT/'run.py'),'--fold',fold,'--trunk',trunk],stdout=h,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
                active[name]=(p,h);print('started Codex '+name,flush=True)
            if time.monotonic()-start>1800:raise TimeoutError('Human finite research budget')
            time.sleep(.7)
        results=[json.loads(p.read_text('utf-8')) for p in (ROOT/'results').glob('*/RESULT.json')]
        write(ROOT/'REPORT.json',{'status':'COMPLETE','evaluations':len(results),'results':results,
           'means':{t:float(np.mean([r['score_delta_vs_matched_local_T2'] for r in results if r['trunk']==t])) for t in ['product','attention']},
           'no_promoted_submission':True,'companion_to_model_controller':True,'seconds':time.monotonic()-start})
        print('Codex independent-function experiment complete',flush=True)
    finally:
        for p,h in active.values():
            if p.poll() is None:p.terminate()
            p.wait(timeout=5);h.close()
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--fold');a.add_argument('--trunk');v=a.parse_args()
    worker(v.fold,v.trunk) if v.fold else main()
