"""All twelve artifacts plus three actual crossfit inner full64 trajectories.

Original five completed artifacts stay bound to their original snapshot.
The engineering audit representatives are declared before audit, after results
are visible; this is not blind scientific preregistration or duplicate trials.
"""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import hashlib,json,subprocess,time,traceback
from pathlib import Path
import numpy as np,psutil
ROOT=Path(__file__).resolve().parent;PYTHON=Path('D:/python/python.exe')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,d):Path(p).write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def metric(y,p):
    w=np.abs(np.asarray(y)-np.asarray(p)).sum(0)/np.abs(y).sum(0)
    return dict(wmape_iron=float(w[0]),wmape_time=float(w[1]),score=float(100-50*w.sum()))
def main():
    if any((ROOT/n).exists() for n in ('AUDIT_DRIVER.json','AUDIT_COMPLETED.json','AUDIT_FAILED.json')):raise FileExistsError('Mixed-source audit already launched')
    p=psutil.Process(os.getpid());write(ROOT/'AUDIT_DRIVER.json',dict(pid=p.pid,created=p.create_time(),exe=p.exe(),cmdline=p.cmdline(),source_sha256=sha(__file__),rebuild_helper_sha256=sha(ROOT/'rebuild_inner_audit.py')))
    start=time.monotonic()
    try:
        s=read(ROOT/'SESSION.json');gate=read(ROOT/'PRE_METRIC_GATE.json');report=read(ROOT/'REPORT.json')
        if not gate['passed'] or not gate['all_blind_complete'] or not read(ROOT/'METADATA_GATE_COMPLETED.json')['passed']:raise ValueError('Valid metadata and blind gates required')
        protected=dict(read(ROOT/'METADATA_GATE_REPAIR.json')['protected_hashes_before'])
        refs=list(s['original_inner_refs'])+gate['blind_artifacts']
        missing=ROOT/'results'/s['missing_inner'];r=read(missing/'RESULT.json')
        refs.append(dict(path=str(missing),source_group='repaired',id=r['id'],fold=r['fold'],stage='inner',result_sha256=sha(missing/'RESULT.json')))
        reps=[ref for ref in refs if ref['stage']=='inner' and ref['id'].startswith('inner_RFR_crossfit_')]
        if len(refs)!=12 or len(reps)!=3:raise ValueError('Expected twelve unique artifacts and three complete representatives')
        write(ROOT/'AUDIT_PLAN.json',dict(artifacts=12,full64_representatives=[dict(id=r['id'],source_group=r['source_group'],path=r['path']) for r in reps],
           engineering_replication_after_results_visible=True,not_blind_scientific_preregistration=True,other9_not_retrained=True,old5_not_repeated_as_trials=True))
        rows=[]
        for ref in refs:
            base=Path(ref['path']);r=read(base/'RESULT.json');group=s['source_groups'][ref['source_group']]
            if sha(base/'RESULT.json')!=ref['result_sha256'] or r['sources']!=group['sources']:raise ValueError('Per-artifact source/result hash drift')
            for name,h in group['sources'].items():
                if sha(Path(group['snapshot'])/name)!=h:raise ValueError('Actual source group drift')
            for name,field in [('model.pkl','model_sha256'),('prediction.npz','prediction_sha256'),('CURVES.json','curves_sha256')]:
                if sha(base/name)!=r[field]:raise ValueError('Artifact hash drift')
            data=s['plans'][r['fold']][r['stage']]
            subprocess.run([str(PYTHON),'-X','utf8','-B',str(ROOT/'snapshot'/'verify_saved.py'),'--out',str(base),'--source',group['snapshot'],'--data',data],check=True,creationflags=subprocess.CREATE_NO_WINDOW|subprocess.BELOW_NORMAL_PRIORITY_CLASS)
            pred=np.load(base/'prediction.npz',allow_pickle=False)['prediction']
            if r['stage']=='inner':
                d=dict(np.load(data,allow_pickle=False))
                if metric(d['selection_y'],pred)!=r['metrics']:raise ValueError('Inner dual metric differs')
            else:
                mref=s['metric_refs'][r['fold']]
                if sha(mref['path'])!=mref['sha256']:raise ValueError('Metric-only reference drift')
                truth=np.load(mref['path'],allow_pickle=False)['y'];rr=next(row for row in report['rows'] if row['job_id']==r['id'])
                if metric(truth,pred)!=rr['metrics']:raise ValueError('Outer dual metric differs')
            rows.append(dict(id=r['id'],source_group=ref['source_group'],actual_path=ref['path'],all_artifact_and_source_hashes_exact=True,saved_inference_exact=True,dual_metric_exact=True))
        receipts=[]
        for ref in reps:
            g=s['source_groups'][ref['source_group']];receipt=ROOT/(ref['id']+'_AUDIT_REBUILD.json')
            subprocess.run([str(PYTHON),'-X','utf8','-B',str(ROOT/'rebuild_inner_audit.py'),'--artifact',ref['path'],'--source',g['snapshot'],
                 '--data',s['plans'][ref['fold']]['inner'],'--seed',str(s['seed']),'--receipt',str(receipt)],check=True,creationflags=subprocess.CREATE_NO_WINDOW|subprocess.BELOW_NORMAL_PRIORITY_CLASS)
            receipts.append(read(receipt))
        if any(sha(path)!=h for path,h in protected.items()):raise ValueError('Protected original/completed artifact changed')
        write(ROOT/'AUDIT_COMPLETED.json',dict(passed=True,artifact_count=12,artifacts=rows,actual_full64_rebuild_count=3,full64_representatives=receipts,
            other9_not_retrained=True,duplicate_training_trials=0,original_source_binding_preserved=True,original_failed_marker_preserved=True,
            all_saved_inference_and_dual_metrics_exact=True,protected_original_artifacts_unchanged=True,elapsed_seconds=time.monotonic()-start))
        reviewed=read(ROOT/'reviewed_jobs.json');reviewed.update(independent_audit_completed=True,independent_audit_sha256=sha(ROOT/'AUDIT_COMPLETED.json'),root_scientific_review_completed=False)
        write(ROOT/'reviewed_jobs.json',reviewed)
        write(ROOT/'FINALIZATION_COMPLETED.json',dict(gate_repair_completed=True,independent_metric_completed=True,independent_artifact_and_representative_audit_completed=True,
            official_training_runs_repeated=0,graph_steps_rewards_unchanged=True,source_group_bindings_preserved=True,report_sha256=sha(ROOT/'REPORT.json'),audit_sha256=sha(ROOT/'AUDIT_COMPLETED.json'),pending_root_review=True))
    except Exception:write(ROOT/'AUDIT_FAILED.json',dict(traceback=traceback.format_exc()));raise
if __name__=='__main__':main()
