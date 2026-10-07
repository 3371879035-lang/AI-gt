"""Local own-inner scorer and GPU dispatcher; truth is never uploaded.

Nine cold chains share a declared 20k real-update budget. Their own learned
posterior controls actual competing dispatch order after 6k observations. This
is bounded research feedback, not autonomous source generation or full Dream.
"""
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import psutil

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from remote import SSH_OPTIONS, HOST
sys.path.insert(0, str(ROOT/'source'))
from policy import priority, RUNGS
from engine import write, sha, ARMS

RROOT = '/home/ubuntu/ai_gt_gpu_20261003/study_energy_v2'
PY = '/home/ubuntu/ai_gt_gpu_20261003_venv/bin/python'


def remote(script, timeout=60):
    r = subprocess.run(['ssh', *SSH_OPTIONS, HOST, PY+' -'], input=script.encode('utf-8'),
                       capture_output=True, timeout=timeout)
    if r.returncode:
        raise RuntimeError(r.stderr.decode('utf-8','replace'))
    return json.loads(r.stdout.decode('utf-8'))


def transfer(source, destination, download=False):
    a = HOST+':'+source if download else str(source)
    b = str(destination) if download else HOST+':'+destination
    subprocess.run(['scp', *SSH_OPTIONS, a, b], capture_output=True, check=True, timeout=90)


def score(scope, prediction_path, anchor_path=None):
    pred = np.load(prediction_path, allow_pickle=False)
    truth = np.load(ROOT.parent/'metric_only'/f'{scope}.npz', allow_pickle=False)
    assert np.array_equal(pred['query_ids'], truth['query_ids'])
    y, p = truth['query_y'], pred['prediction']
    assert y.shape == p.shape and np.isfinite(p).all() and (p>0).all()
    wmape = np.abs(y-p).sum(0)/np.abs(y).sum(0)
    paired_se = 0.
    if anchor_path:
        anchor=np.load(anchor_path, allow_pickle=False)
        assert np.array_equal(anchor['query_ids'],pred['query_ids'])
        gain=50*(np.abs(y-anchor['prediction'])-np.abs(y-p))/np.abs(y).sum(0)*len(y)
        paired_se=float(gain.sum(1).std(ddof=1)/np.sqrt(len(y)))
    return dict(score=float(100-50*wmape.sum()), wmape_iron=float(wmape[0]),
                wmape_time=float(wmape[1]), paired_se=paired_se,
                query_truth_stays_local=True, evidence='reused own-inner only')


def launch(chain, state, freeze):
    target=state['target']; name=f'{chain}__to{target:05d}'
    out=RROOT+'/results/'+name
    entry=next(v for v in freeze['packets'] if v['scope']==state['scope'])
    job=dict(id=name, arm=state['arm'], scope=state['scope'], seed=state['seed'],
        packet=RROOT+'/input_packets/'+entry['file'], packet_sha256=entry['sha256'],
        out=out, target_steps=target, source_hashes=freeze['source_hashes'],
        parent=state.get('parent'), parent_sha256=state.get('parent_sha256'),
        checkpoint_points=RUNGS, math_gate=RROOT+'/MODEL_GATE_cuda.json',
        math_gate_sha256=freeze['math_gate_sha256'], contracts_gate=RROOT+'/CONTRACTS_CUDA.json',
        contracts_gate_sha256=freeze['contracts_gate_sha256'], torch_num_threads=freeze['threads_per_worker'])
    local=ROOT/'jobs'/f'{name}.json'; write(local,job)
    transfer(local,RROOT+'/jobs/'+local.name)
    launched=remote(f'''import json, os, subprocess
from pathlib import Path
out=Path({out!r})
if out.exists(): raise RuntimeError('Existing segment preserved; no duplicate start')
out.mkdir(parents=True)
log=open(out/'worker.log','ab')
p=subprocess.Popen([{PY!r},'-B',{RROOT+'/source/worker.py'!r},'--job',{RROOT+'/jobs/'+local.name!r}],stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True,env=dict(os.environ,OMP_NUM_THREADS={str(freeze['threads_per_worker'])!r},MKL_NUM_THREADS={str(freeze['threads_per_worker'])!r},OPENBLAS_NUM_THREADS={str(freeze['threads_per_worker'])!r},CUBLAS_WORKSPACE_CONFIG=':4096:8'))
print(json.dumps(dict(pid=p.pid,out=str(out))))
''')
    state.update(status='running', active_id=name, active_out=out, launch=launched)


def statuses(active):
    paths={k:v['active_out'] for k,v in active.items()}
    return remote(f'''import json, pathlib, psutil
results={{}}
for name,folder in {paths!r}.items():
    p=pathlib.Path(folder); item={{}}
    for field,file in [('result','RESULT.json'),('failed','FAILED.json'),('progress','PROGRESS.json')]:
        if (p/file).exists(): item[field]=json.loads((p/file).read_text())
    if (p/'DRIVER.json').exists():
        d=json.loads((p/'DRIVER.json').read_text());item['identity']=d
        try:
            q=psutil.Process(d['pid'])
            item['alive']=q.create_time()==d['created'] and q.exe()==d['exe'] and q.cmdline()==d['cmdline']
        except psutil.Error: item['alive']=False
    results[name]=item
print(json.dumps(results))
''')


def close_report(chains, decisions, elapsed):
    # All observed points, no official/test outcomes. Scientific root review and
    # independent decoder audit are still required before any promotion.
    rows=[]
    for name,v in chains.items():
        if not v['points']: continue
        best=max(v['points'],key=lambda p:p['score'])
        fit= v.get('fit_evals',{}).get(str(best['step']))
        rows.append(dict(chain=name,scope=v['scope'],arm=v['arm'],status=v['status'],
            completed_steps=v['steps'],initial_score=v['points'][0]['score'],
            best_completed_point=best,all_completed_points=v['points'],best_point_FIT=fit,
            actual_update_total=v['steps']))
    write(ROOT/'REPORT.json',dict(chains=rows,actual_new_updates=sum(v['steps'] for v in chains.values()),
        elapsed_seconds=elapsed,all_three_folds_required=True,independent_audit_pending=True,
        strong_sameFIT_control_pending=True,new_submission_zip=False,
        root_causal_interpretation_pending=True,official_score_gain_claimed=False,
        complete_DreamRSI_RRSI=False,decisions=decisions))


def main():
    freeze=json.loads((ROOT/'FREEZE.json').read_text())
    assert freeze['source_hashes']=={n:sha(ROOT/'source'/n) for n in freeze['source_hashes']}
    assert sha(__file__)==freeze['controller_sha256']
    assert sha(ROOT/'source/policy.py')==freeze['policy_sha256']
    assert sha(ROOT.parent/'remote.py')==freeze['transport_sha256']
    if (ROOT/'DRIVER.json').exists(): raise RuntimeError('Already recorded controller; no blind restart')
    me=psutil.Process(); write(ROOT/'DRIVER.json',dict(pid=me.pid,created=me.create_time(),exe=me.exe(),cmdline=me.cmdline()))
    chains={}
    for entry in freeze['packets']:
        fold=int(entry['scope'].split('_')[1][1:])
        for arm in ARMS:
            name=entry['scope']+'_'+arm
            chains[name]=dict(scope=entry['scope'],arm=arm,seed=263003+fold,status='queued',
                target=6000,steps=0,points=[],acquisition=1e30,fit_evals={})
    decisions=[]; start=time.monotonic(); max_workers=freeze['max_workers']
    while True:
        active={k:v for k,v in chains.items() if v['status']=='running'}
        queue=[(k,v) for k,v in chains.items() if v['status']=='queued']
        queue.sort(key=lambda pair:(-pair[1]['acquisition'],pair[0]))
        for k,v in queue[:max(0,max_workers-len(active))]: launch(k,v,freeze)
        active={k:v for k,v in chains.items() if v['status']=='running'}
        if not active: break
        snapshot=statuses(active)
        for k,info in snapshot.items():
            v=chains[k]
            if info.get('failed'):
                v.update(status='implementation_failed',failure=info['failed']); continue
            if info.get('result'):
                out=ROOT/'results'/v['active_id'];out.mkdir(parents=True,exist_ok=True)
                # Download original RESULT bytes. Never parse/rewrite a receipt
                # then compare Windows CRLF hash with remote LF hash.
                transfer(v['active_out']+'/RESULT.json',out/'RESULT.json',True)
                res=json.loads((out/'RESULT.json').read_text())
                v['last_result']=res
                for step in RUNGS:
                    if (step==0 and v['points']) or (step!=0 and not v['steps']<step<=res['completed_steps']): continue
                    pred=f'prediction{step:05d}.npz';fiteval=f'FIT_EVAL{step:05d}.json'
                    transfer(v['active_out']+'/'+pred,out/pred,True)
                    transfer(v['active_out']+'/'+fiteval,out/fiteval,True)
                    if step==0: v['baseline']=str(out/pred)
                    metric=score(v['scope'],out/pred,None if step==0 else v['baseline'])
                    v['points'].append(dict(step=step,prediction=str(out/pred),**metric))
                    v['fit_evals'][str(step)]=json.loads((out/fiteval).read_text())
                new_updates=res['completed_steps']-v['steps']
                v.update(steps=res['completed_steps'],parent=res['checkpoint'],parent_sha256=res['checkpoint_sha256'])
                action=priority(v['points'],res['elapsed_seconds']/max(1,new_updates))
                event=dict(chain=k,completed_result_sha256=sha(out/'RESULT.json'),actual_feedback=v['points'][-1],**action)
                decisions.append(event);v['last_decision']=action
                if action.get('action')=='continue': v.update(status='queued',target=action['target'],acquisition=action['acquisition'])
                else: v['status']=action['action']
                write(ROOT/'POLICY_DECISIONS.json',decisions)
                write(ROOT/'LATEST_COMPLETED_ANALYSIS.json',dict(event=event,
                    FIT_curve=[dict(step=p['step'],FIT_eval=v['fit_evals'].get(str(p['step'])),inner=p) for p in v['points']],
                    unique_cause_proven=False,root_review_pending=True,
                    direct_PICNN_active_capacity_different=True,independent_training_noise_calibrated=False))
            elif info.get('alive') is False:
                v.update(status='interrupted_preserved',reason='Recorded identity ended without RESULT/FAILED; cause unknown; no reset')
        running=sum(v['status']=='running' for v in chains.values())
        write(ROOT/'STATE.json',dict(state='training_active' if running else 'feedback_scheduling',
            chains=chains,active_workers=running,queued=sum(v['status']=='queued' for v in chains.values()),
            max_workers=max_workers,actual_inner_feedback_dispatch=True,query_truth_physically_absent_on_server=True,
            elapsed_seconds=time.monotonic()-start,all_source_frozen=True))
        time.sleep(8)
    close_report(chains,decisions,time.monotonic()-start)
    write(ROOT/'COMPLETED.json',dict(active_workers=0,queued=0,chains=chains,
        actual_updates=sum(v['steps'] for v in chains.values()),elapsed_seconds=time.monotonic()-start,
        independent_audit_pending=True,scientific_gain_unproven=True))


if __name__=='__main__':
    try: main()
    except Exception:
        import traceback
        write(ROOT/'CONTROLLER_FAILED.json',dict(traceback=traceback.format_exc(),
            active_workers_not_killed=True,automatic_restart=False))
        raise
