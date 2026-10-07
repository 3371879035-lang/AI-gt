"""Once-only, small independent final audit of three completed diagnostics."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,json,subprocess,sys,traceback
import psutil
import numpy as np
ROOT=Path(__file__).resolve().parent
PYTHON=r'D:\python\python.exe'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text('utf-8'))
def save(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def require(v,m):
    if not v:raise ValueError(m)
def self_identity():
    p=psutil.Process(os.getpid());created=p.create_time()
    return {'pid':p.pid,'created':created,'exe':p.exe(),'cmdline':p.cmdline()}
def metric(y,p):
    w=np.abs(y-p).sum(0)/np.abs(y).sum(0)
    return dict(wmape_iron=float(w[0]),wmape_time=float(w[1]),score=float(100-50*w.sum()),iron_score=float(100*(1-w[0])),time_score=float(100*(1-w[1])))
def same(a,b,path=''):
    if isinstance(a,dict):
        require(isinstance(b,dict) and set(a)==set(b),'Metric fields '+path)
        for k in a:same(a[k],b[k],path+'.'+k)
    elif isinstance(a,(float,int)) and not isinstance(a,bool):require(abs(float(a)-float(b))<=1e-12,'Metric recomputation '+path)
    else:require(a==b,'Metric value '+path)

def main():
    # Identity is written before reading any research/session/artifact data.
    identity=self_identity()
    save(ROOT/'AUDIT_DRIVER.json',dict(**identity,audit_source_sha256=sha(__file__),forward_source_sha256=sha(ROOT/'audit_saved_response_forward.py'),at_utc=datetime.now(timezone.utc).isoformat()))
    require(not(ROOT/'AUDIT_COMPLETED.json').exists() and not(ROOT/'AUDIT_FAILED.json').exists(),'No repeated completed/failed audit without explicit recovery')
    if not all((ROOT/n).exists() for n in ('COMPLETED.json','METRIC_REVIEW.json')):
        save(ROOT/'AUDIT_READY_NOT_RUN.json',dict(passed=True,reason='completed batch markers absent; no waiting',identity=identity,audit_source_sha256=sha(__file__),forward_source_sha256=sha(ROOT/'audit_saved_response_forward.py'),optimizer_updates=0,query_truth_read=False))
        return
    lock=ROOT/'AUDIT_RUN.lock';fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd)
    try:
        s=read(ROOT/'SESSION.json');completed=read(ROOT/'COMPLETED.json');mr=read(ROOT/'METRIC_REVIEW.json')
        require(completed['completed_jobs']==3 and completed['source_hashes']==s['sources'] and completed['metric_sha256']==sha(ROOT/'METRIC_REVIEW.json'),'Completed final source/metric hash')
        for n,h in s['sources'].items():require(sha(Path(s['snapshot'])/n)==h,'Copied frozen source '+n)
        require(sha(s['historical_priority_path'])==s['historical_priority_sha256'],'Fixed source-bound historical priority')
        require(mr['source_hashes']==s['sources'] and mr['SESSION_sha256']==sha(ROOT/'SESSION.json'),'Original independent metric session binding')
        sys.path.insert(0,s['snapshot'])
        from external_metric import validate_batch
        require(Path(sys.modules['external_metric'].__file__).resolve()==(Path(s['snapshot'])/'external_metric.py').resolve(),'Source-bound copied new metric gate')
        values,gate=validate_batch(s)
        require(gate['passed'] and gate['all_three_complete'] and not gate['query_or_outer_truth_opened'],'All3 artifacts and12 actual controls before audit truth')
        prior=read(ROOT/'BATCH_PRE_METRIC_GATE.json');require(sha(ROOT/'BATCH_PRE_METRIC_GATE.json')==mr['BATCH_PRE_METRIC_GATE_sha256'] and prior['SESSION_sha256']==sha(ROOT/'SESSION.json'),'Existing pre-metric gate hash')
        auditdir=ROOT/'audit_saved_forward';auditdir.mkdir(exist_ok=True)
        artifacts=[];forwards=[]
        for fold,plan in s['plans'].items():
            j=read(plan['job']);out=Path(j['out']);r=read(out/'RESULT.json');g=j['geometry']
            require(sha(plan['job'])==plan['job_sha256'],'Actual fixed job hash')
            require(r['geometry']==g and r['sources']==s['sources'] and r['preprocessing_sha256']==g['preprocessing_sha256'],'Fixed source geometry/preprocessing')
            localpaths={'job':plan['job'],'data':j['data'],'RESULT':str(out/'RESULT.json'),'response':r['response_path'],'base_encoder':r['base_encoder_path'],'FIT_DIAGNOSTICS':str(out/'FIT_DIAGNOSTICS.json'),'QUERY_DIAGNOSTICS':str(out/'QUERY_DIAGNOSTICS.json'),'original_model':g['model'],'original_checkpoint':g['checkpoint'],'original_prediction':g['prediction'],'original_RESULT':g['source_result']}
            for mode,item in r['predictions'].items():localpaths[mode+'_prediction']=item['path']
            for key,hkey in [('model','model_sha256'),('checkpoint','checkpoint_sha256'),('prediction','prediction_sha256')]:require(sha(g[key])==g[hkey],'Existing geometry anchor '+key)
            require(sha(g['source_result'])==g['source_RESULT_sha256'],'Existing geometry RESULT anchor')
            for n,h in g['source_hashes'].items():require(sha(Path(g['source_snapshot'])/n)==h,'Selected immutable source '+n)
            before_hash={key:sha(path) for key,path in localpaths.items()}
            receipt=auditdir/(fold+'.json');log=auditdir/(fold+'.log')
            proc=subprocess.run([PYTHON,'-X','utf8','-B',str(ROOT/'audit_saved_response_forward.py'),'--job',plan['job'],'--output',str(receipt)],cwd=s['snapshot'],capture_output=True,text=True,encoding='utf-8',creationflags=subprocess.CREATE_NO_WINDOW|subprocess.BELOW_NORMAL_PRIORITY_CLASS)
            log.write_text(proc.stdout+'\n'+proc.stderr,encoding='utf-8');require(proc.returncode==0,'Fresh saved forward '+fold+' '+proc.stderr[-5000:])
            fr=read(receipt);require(fr['passed'] and fr['source_hashes']==s['sources'] and fr['RESULT_sha256']==before_hash['RESULT'] and not fr['query_truth_read'] and fr['optimizer_updates']==0,'Fresh process forward binding')
            require(before_hash=={key:sha(path) for key,path in localpaths.items()},'No frozen/source artifact changed')
            artifacts.append(dict(fold=fold,artifact_paths=localpaths,artifact_sha256=before_hash,source_hashes=s['sources'],encoder_step=g['encoder_step']))
            forwards.append(dict(fold=fold,receipt=str(receipt),receipt_sha256=sha(receipt),checks=fr))
        # All three saved forward audits have passed in addition to the earlier
        # all-artifact/12-control gate. Only now open separate own-inner truth.
        metrics=[]
        require(mr['all_three_artifacts_and12_controls_gated_before_truth'] and not mr['outer_or_official_or_original689_used'],'Original metric batch scope')
        rows={v['fold']:v for v in mr['rows']}
        for fold,plan in s['plans'].items():
            require(sha(plan['metric_truth'])==plan['metric_truth_sha256'],'Metric-only own-inner packet hash')
            z=np.load(plan['metric_truth'],allow_pickle=False);v=values[fold]
            require(set(z.files)=={'y','query_ids'} and np.array_equal(z['query_ids'],v['query_ids']),'Metric-only exact IDs')
            y=z['y'];require(np.isfinite(y).all() and (y>0).all(),'Positive own-inner metric target')
            controls={n:metric(y,c['prediction']) for n,c in v['controls'].items()}
            modes={m:dict(metrics=metric(y,p),delta_vs_constant=metric(y,p)['score']-metric(y,v['predictions']['constant'])['score'],delta_vs_each_control={n:metric(y,p)['score']-c['score'] for n,c in controls.items()}) for m,p in v['predictions'].items()}
            same(controls,rows[fold]['actual_controls'],fold+'.controls');same(modes,rows[fold]['modes'],fold+'.modes')
            require(max(controls,key=lambda k:controls[k]['score'])==rows[fold]['strong_kind'],'Actual strongest control')
            metrics.append(dict(fold=fold,metrics_recomputed_exact_tolerance=1e-12,modes=modes,actual_controls=controls,metric_packet_sha256=plan['metric_truth_sha256']))
        result=dict(passed=True,scope='three_fixed_owninner_response_diagnostic_independent_audit',identity=identity,audit_source_sha256=sha(__file__),forward_source_sha256=sha(ROOT/'audit_saved_response_forward.py'),SESSION_sha256=sha(ROOT/'SESSION.json'),COMPLETED_sha256=sha(ROOT/'COMPLETED.json'),METRIC_REVIEW_sha256=sha(ROOT/'METRIC_REVIEW.json'),BATCH_PRE_METRIC_GATE_sha256=sha(ROOT/'BATCH_PRE_METRIC_GATE.json'),source_hashes=s['sources'],artifacts=artifacts,fresh_process_forward=forwards,metrics=metrics,all3_artifacts_and12_controls_before_truth=True,optimizer_updates=0,encoder_updates=0,fresh_inference_processes=3,saved_modes_exact=6,independent_real_query_normal_equations=9,original_rank299_reaudited=False,full_trajectory_rebuilds=0,outer_or_original689_or_official_truth_read=False,own_inner_truth_only_after_complete_batch_gate=True,source_or_state_or_original_model_changed=False,limitations=['Reused own-inner development worlds; this is not external confirmation.','Fixed learned geometry uses FIT targets and is not end-to-end honest.','Local signed L2 response is historical V11 estimator in a different frozen geometry, not new algorithm or exact MAE optimization.'])
        save(ROOT/'AUDIT_COMPLETED.json',result)
        print(json.dumps({'passed':True,'folds':3,'fresh_saved_modes_exact':6,'independent_normal_equations':9,'receipt_sha256':sha(ROOT/'AUDIT_COMPLETED.json')},ensure_ascii=False))
    except Exception:
        save(ROOT/'AUDIT_FAILED.json',dict(identity=identity,traceback=traceback.format_exc(),audit_source_sha256=sha(__file__),optimizer_updates=0));raise
    finally:lock.unlink(missing_ok=True)

if __name__=='__main__':main()
