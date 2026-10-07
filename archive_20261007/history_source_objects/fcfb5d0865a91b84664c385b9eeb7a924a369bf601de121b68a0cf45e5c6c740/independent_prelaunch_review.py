"""Read-only source/data/control gate after preparation; no fitting or scoring."""
from pathlib import Path
import hashlib,json,os
import numpy as np

ROOT=Path(__file__).resolve().parent
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def require(x,m):
    if not x:raise ValueError(m)
def main():
    s=read(ROOT/'SESSION.json');state=read(ROOT/'STATE.json');ready=read(ROOT/'READY.json')
    checks=[]
    for n,h in s['sources'].items():
        require(sha(Path(s['snapshot'])/n)==h,'Frozen source identity '+n)
        compile((Path(s['snapshot'])/n).read_text(encoding='utf-8-sig'),n,'exec')
    checks.append('ten_frozen_sources_hash_and_syntax_exact')
    tests=read(ROOT/'TESTS.json');resource=read(ROOT/'RESOURCE_TESTS.json');gate=read(ROOT/'CONTROLLER_ENGINEERING_GATE.json')
    require(tests['status']=='passed' and tests['check_count']==10,'Actual model checks')
    for n,h in tests['sources'].items():require(sha(ROOT/n)==h,'Tested source identity '+n)
    require(resource['status']=='passed' and resource['check_count']==6,'Actual resource checks')
    require(s['sources']['resource_gate.py']==resource['helper_sha256'],'Shared helper tested bytes')
    require(sha(ROOT/'TESTS.json')==gate['model_worker_gate_sha256'],'Model test receipt binding')
    require(sha(ROOT/'RESOURCE_TESTS.json')==gate['shared_resource_gate_sha256'],'Resource receipt binding')
    require(sha(ROOT/'CONTROLLER_ENGINEERING_GATE.json')==s['engineering_gate_sha256'],'Gate/session binding')
    checks.append('model_resource_protocol_receipts_bound_to_actual_frozen_bytes')
    require(len(state['jobs'])==9 and len(s['grammar'])==3 and len(s['control_refs'])==3,'Nine new chains plus reused controls')
    require(not(ROOT/'DRIVER.json').exists() and not(ROOT/'STOP').exists(),'Prepared before unique root launch')
    require(state['completed_segments']==0 and all(v['completed_steps']==-1 and v['status']=='ready' for v in state['jobs'].values()),'No long research training')
    require(s['max_workers']==9 and s['global_task_limit']==14 and s['minimum_free_gb']==3. and s['start_below_cpu_percent']==92.,'Root shared resource contract')
    checks.append('exact_nine_prepared_not_started_and_shared_worker14_CPU92_RAM3_contract')
    require(s['deadline_iso']=='2026-10-03T03:00:00+00:00','Authorized 11:00 Beijing deadline')
    folds={}
    for f,p in s['plans'].items():
        require(sha(p['blind_inner'])==p['blind_inner_sha256'],'Blind packet hash '+f)
        require(sha(p['metric_truth'])==p['metric_truth_sha256'],'Metric-only packet hash '+f)
        d=np.load(p['blind_inner'],allow_pickle=False)
        require(set(d.files)=={'fit_x','fit_y','fit_ids','query_x','query_ids'},'Five-key physical worker data')
        require(not set(d['fit_ids'])&set(d['query_ids']),'FIT/query ID exclusion')
        require(hashlib.sha256(d['query_ids'].tobytes()).hexdigest()==p['query_ID_sha256'],'Frozen actual query IDs')
        counts={}
        for k,c in s['historical_source_refs'][f].items():
            for name in ('result','prediction','curves','model','model_joblib'):
                if name in c:require(sha(c[name])==c[name+'_sha256'],'Actual historical artifact identity '+f+'/'+k+'/'+name)
            r=read(c['result']);require(r['stage']=='inner' and r['fold']==f,'Actual own-inner historical role')
            z=np.load(c['prediction'],allow_pickle=False)
            require(np.array_equal(z['query_ids'],d['query_ids']),'Actual same-fold IDs '+f+'/'+k)
            require(z['prediction'].shape==(len(d['query_ids']),2) and np.isfinite(z['prediction']).all(),'Finite actual control predictions')
            if k=='T2':require(np.array_equal(z['prediction'],d['query_x'][:,22:24]),'Historical actual T2 matches unchanged lawful query parent')
            counts[k]=dict(actual_result_sha256=c['result_sha256'],prediction_sha256=c['prediction_sha256'],same_query_ID_exact=True)
        folds[f]=dict(fit_rows=len(d['fit_ids']),query_rows=len(d['query_ids']),controls=counts)
    checks.append('all_three_blind_fold_roles_and_actual_T2_forest_C063_artifact_ID_gates')
    for jid,row in state['jobs'].items():
        j=row['base_job'];require(not any('truth' in k or 'selection' in k for k in j),'No query truth path in worker job')
        require(j['stage']=='inner' and j['sources']==s['sources'] and j['seed']==s['seed'],'Frozen worker source/config identity')
        require(j['config']['origin']=='time' and j['config']['mechanism']=='row_only','Declared base only')
        require(j['config']['max_steps']==32768 and j['config']['lr']==.001 and j['config']['auxiliary_weight']==.01 and j['config']['context_size']==96 and j['config']['query_batch']==32,'Unchanged learning risk/budget')
    checks.append('every_worker_job_physically_blind_and_declared_fixed_learning_contract')
    receipt=dict(passed=True,checks=checks,sources=s['sources'],SESSION_sha256=sha(ROOT/'SESSION.json'),READY_sha256=sha(ROOT/'READY.json'),
        folds=folds,model_optimizer_updates=0,selection_truth_read=False,outer_truth_read=False,old_snapshots_modified=False,
        long_training_started=False,only_source_ID_artifact_checks=True,old_controls_retrained=False,
        old_control_budget_scope='Actual completed trajectory up to 14336 only; no claim of matched old continuation beyond its completed source.',
        independent_training_confidence=False,development_folds_reused=True)
    target=ROOT/'INDEPENDENT_PRELAUNCH_REVIEW.json';temp=target.with_suffix('.json.partial')
    temp.write_text(json.dumps(receipt,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8');os.replace(temp,target)
    print(json.dumps(dict(passed=True,checks=len(checks),receipt=str(target),receipt_sha256=sha(target)),ensure_ascii=False))
if __name__=='__main__':main()
