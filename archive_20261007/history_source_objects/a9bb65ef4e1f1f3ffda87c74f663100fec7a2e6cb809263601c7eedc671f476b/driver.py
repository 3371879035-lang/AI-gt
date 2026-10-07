"""Local feedback controller for private GPU workers. Inner truth stays local.

The model's per-chain Bayesian action controls actual next GPU segments. Root
chooses a finite tested mechanism family; arbitrary self-generated research code,
RL and full Dream-RSI/RRSI replication are not claimed.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import psutil
from remote import SSH_OPTIONS,HOST

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'source'))
from policy import select
RROOT='/home/ubuntu/ai_gt_gpu_20261003/study_v1'
PY='/home/ubuntu/ai_gt_gpu_20261003_venv/bin/python'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    q=p.with_name(p.name+'.partial');q.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8');os.replace(q,p)
def remote(script):
    r=subprocess.run(['ssh',*SSH_OPTIONS,HOST,PY+' -'],input=script.encode(),capture_output=True,timeout=30)
    if r.returncode:raise RuntimeError(r.stderr.decode('utf-8','replace'))
    return json.loads(r.stdout.decode())
def transfer(source,destination,download=False):
    src=(HOST+':'+source) if download else str(source)
    dst=str(destination) if download else (HOST+':'+destination)
    subprocess.run(['scp',*SSH_OPTIONS,src,dst],check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=90)
def metrics(y,p):
    assert y.shape==p.shape and np.isfinite(p).all()
    return dict(score=float(100-50*np.abs(y-p).sum(0).dot(1/np.abs(y).sum(0))),
        wmape_iron=float(np.abs(y[:,0]-p[:,0]).sum()/np.abs(y[:,0]).sum()),
        wmape_time=float(np.abs(y[:,1]-p[:,1]).sum()/np.abs(y[:,1]).sum()))
def conditional_se(y,p):
    # Conditional on this saved predictor and reused rows; not training noise.
    contribution=50*np.abs(y-p)/np.abs(y).sum(0)*len(y)
    return float(contribution.sum(1).std(ddof=1)/np.sqrt(len(y)))

def score_vector(scope,path):
    v=np.load(path,allow_pickle=False)
    truth=np.load(ROOT/'metric_only'/f'{scope}.npz',allow_pickle=False)
    assert np.array_equal(v['query_ids'],truth['query_ids'])
    result=metrics(truth['query_y'],v['prediction'])
    result['conditional_se']=conditional_se(truth['query_y'],v['prediction'])
    return result

def paired_noise(scope,path,baseline):
    truth=np.load(ROOT/'metric_only'/f'{scope}.npz',allow_pickle=False)
    a=np.load(path,allow_pickle=False);b=np.load(baseline,allow_pickle=False)
    assert np.array_equal(a['query_ids'],b['query_ids'])
    y=truth['query_y'];p=a['prediction'];q=b['prediction']
    gain=50*(np.abs(y-q)-np.abs(y-p))/np.abs(y).sum(0)*len(y)
    return float(gain.sum(1).std(ddof=1)/np.sqrt(len(y)))

def launch(chain,state,target,freeze):
    name=f'{chain}__to{target:05d}';local=ROOT/'jobs'/f'{name}.json'
    scope=state['scope'];entry=next(x for x in freeze['packets'] if x['scope']==scope)
    out=f'{RROOT}/results/{name}'
    job=dict(id=name,scope=scope,risk=state['risk'],out=out,target_steps=target,
        packet=RROOT+'/input_packets/'+entry['file'],packet_sha256=entry['sha256'],
        source_hashes=freeze['source_hashes'],parent=state.get('parent'),parent_sha256=state.get('parent_sha256'),
        prediction_points=[p for p in [500,1000,2000,4000,6000] if state['steps']<p<=target])
    write(local,job);transfer(local,RROOT+'/jobs/'+local.name)
    script=f'''import subprocess, json, os
from pathlib import Path
root=Path({RROOT!r}); out=Path({out!r})
if (out/'RESULT.json').exists() or (out/'FAILED.json').exists() or (out/'DRIVER.json').exists():
    raise RuntimeError('A launch is already recorded; no duplicate segment')
out.mkdir(parents=True,exist_ok=True)
log=open(out/'worker.log','ab')
p=subprocess.Popen([{PY!r},'-B',str(root/'source/worker.py'),'--job',str(root/'jobs/{local.name}')],stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True,env=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',CUBLAS_WORKSPACE_CONFIG=':4096:8'))
print(json.dumps(dict(pid=p.pid,out=str(out))))
'''
    r=remote(script);state.update(active_id=name,active_out=out,launch=r,status='running')
    return r

def status(active):
    # Only recorded worker identities are inspected. GPU status is aggregate.
    paths={k:v['active_out'] for k,v in active.items()}
    script=f'''import json, pathlib
import psutil
data={{}}
for name,path in {paths!r}.items():
    p=pathlib.Path(path); item={{'result':None,'failed':None,'alive':None}}
    for field,file in [('result','RESULT.json'),('failed','FAILED.json')]:
        if (p/file).exists():item[field]=json.loads((p/file).read_text())
    if (p/'PROGRESS.json').exists():item['progress']=json.loads((p/'PROGRESS.json').read_text())
    if (p/'DRIVER.json').exists():
        d=json.loads((p/'DRIVER.json').read_text());item['identity']=d
        try:
            q=psutil.Process(d['pid'])
            item['alive']=q.create_time()==d['created'] and q.exe()==d['exe'] and q.cmdline()==d['cmdline']
        except psutil.Error:item['alive']=False
    data[name]=item
print(json.dumps(data))
'''
    return remote(script)

def main():
    p=argparse.ArgumentParser();p.add_argument('--max-workers',type=int,default=4);a=p.parse_args()
    freeze=json.loads((ROOT/'FREEZE.json').read_text());assert freeze['source_hashes']=={n:sha(ROOT/'source'/n) for n in freeze['source_hashes']}
    if (ROOT/'DRIVER.json').exists():raise RuntimeError('Controller already recorded; no blind restart')
    me=psutil.Process();write(ROOT/'DRIVER.json',dict(pid=me.pid,created=me.create_time(),exe=me.exe(),cmdline=me.cmdline()))
    chains={f"{v['scope']}_{risk}":dict(scope=v['scope'],risk=risk,steps=0,points=[],status='queued',target=2000)
            for v in freeze['packets'] for risk in ['log_mse','physical_mae']}
    write(ROOT/'STATE.json',dict(chains=chains,state='GPU_training_queued',max_workers=a.max_workers))
    start=time.monotonic();decisions=[]
    while True:
        active={k:v for k,v in chains.items() if v['status']=='running'}
        queue=[(k,v) for k,v in chains.items() if v['status']=='queued']
        # Learned acquisition order only uses feedback already observed.
        queue.sort(key=lambda kv:(-kv[1].get('acquisition',0),kv[0]))
        for k,v in queue[:max(0,a.max_workers-len(active))]:launch(k,v,v['target'],freeze)
        active={k:v for k,v in chains.items() if v['status']=='running'}
        if not active:break
        current=status(active)
        for k,info in current.items():
            v=chains[k]
            if info.get('failed'):
                v['status']='implementation_failure';v['failure']=info['failed'];continue
            if info.get('result'):
                res=info['result'];out=Path(ROOT/'results'/v['active_id']);out.mkdir(parents=True,exist_ok=True)
                write(out/'RESULT.json',res)
                if v['steps']==0:
                    transfer(v['active_out']+'/initial_prediction.npz',out/'initial_prediction.npz',True)
                    v['baseline_prediction']=str(out/'initial_prediction.npz')
                    score=score_vector(v['scope'],out/'initial_prediction.npz');v['points'].append(dict(step=0,paired_se=0.,**score))
                points=[s for s in [500,1000,2000,4000,6000] if v['steps']<s<=res['completed_steps']]
                for s in points:
                    file=f'prediction{s:05d}.npz';transfer(v['active_out']+'/'+file,out/file,True)
                    if s==res['completed_steps']:assert sha(out/file)==res['prediction_sha256']
                    score=score_vector(v['scope'],out/file)
                    se=paired_noise(v['scope'],out/file,v['baseline_prediction'])
                    v['points'].append(dict(step=s,paired_se=se,**score))
                new_steps=res['completed_steps']-v['steps']
                v['steps']=res['completed_steps'];v['parent']=res['checkpoint'];v['parent_sha256']=res['checkpoint_sha256']
                cost=res['elapsed_seconds']/max(1,new_steps)
                action=select(v['points'],v['points'][0]['score'],cost,mode=freeze['selected_policy'])
                decisions.append(dict(chain=k,actual_completed_result=res['id'],actual_feedback=v['points'][-1],**action))
                v['last_decision']=action
                if action['action']=='continue':v.update(status='queued',target=action['target'],acquisition=action.get('acquisition_gain_per_second',0))
                else:v['status']=action['action']
                write(ROOT/'POLICY_DECISIONS.json',decisions)
            elif info.get('alive') is False:
                v['status']='interrupted_preserved';v['interruption']='Recorded identity ended without RESULT/FAILED. Cause unknown; no automatic reset.'
        running=sum(v['status']=='running' for v in chains.values())
        write(ROOT/'STATE.json',dict(chains=chains,state='GPU_training_active' if running else 'feedback_scheduling',
            active_workers=running,queued=sum(v['status']=='queued' for v in chains.values()),
            actual_inner_feedback_used_for_next_jobs=True,query_truth_only_local_metric_process=True,
            complete_DreamRSI_RRSI=False,max_workers=a.max_workers,elapsed_seconds=time.monotonic()-start))
        if time.monotonic()-start>4*3600:
            # No process is killed. Freeze further dispatch; active segments finish.
            for v in chains.values():
                if v['status']=='queued':v['status']='administrative_wallclock_cap'
        time.sleep(8)
    write(ROOT/'COMPLETED.json',dict(chains=chains,decisions=decisions,elapsed_seconds=time.monotonic()-start,
        active_workers=0,new_submission_zip=False,official_score_gain_claimed=False))

if __name__=='__main__':
    try:main()
    except Exception:
        import traceback
        write(ROOT/'CONTROLLER_FAILED.json',dict(traceback=traceback.format_exc(),
            active_workers_not_killed=True,automatic_restart=False))
        raise
