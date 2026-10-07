"""Necessary real zero-update blind worker/external-selection contract gates."""
from pathlib import Path
import contextlib,copy,hashlib,json,subprocess,time
import numpy as np
import controller,external_metric,prepare
ROOT=Path(__file__).resolve().parent
PYTHON=r'D:\python\python.exe'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def require(x,m):
    if not x:raise ValueError(m)
def save(p,v):p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def run():
    started=time.time();g=ROOT/'controller_gates_controls_repaired';require(not g.exists(),'Never repeat a zero-update gate folder');g.mkdir()
    grammar=read(ROOT/'GRAMMAR.json');core=read(ROOT.parent/'deep_transformer/SESSION.json');p=core['plans']['dev0']['inner']
    z=np.load(p,allow_pickle=False);blind=g/'blind.npz';truth=g/'own_inner_metric.npz'
    np.savez_compressed(blind,**{k:z[k] for k in ('fit_x','fit_y','fit_ids','query_x','query_ids')})
    np.savez_compressed(truth,y=z['selection_y'],query_ids=z['query_ids'])
    sources={n:sha(ROOT/n) for n in ['common.py','column_runtime.py','deep_model.py','recovery_model.py','worker.py','resource_gate.py','policy.py','controller.py','external_metric.py','prepare.py']}
    out=g/'actual_zero_worker';jp=g/'jobs/actual_zero.json';job=dict(id='actual_zero',stage='inner',fold='dev0',config=grammar['new_configs'][0],seed=core['seed'],sources=sources,
        data=str(blind),data_sha256=sha(blind),out=str(out),target_steps=0,parent_checkpoint=None,parent_checkpoint_sha256=None,resource_threads=1)
    save(jp,job)
    r=subprocess.run([PYTHON,'-X','utf8','-B',str(ROOT/'worker.py'),'--job',str(jp)],capture_output=True,text=True,encoding='utf-8')
    require(r.returncode==0,'Actual zero-update worker failed '+r.stderr)
    result=read(out/'RESULT.json');require(result['completed_steps']==0 and not any(k in result for k in ('metrics','inner_score','selection_y')),'Worker did not inspect query truth')
    require(read(out/'STAGES.json')==[],'No optimizer updates')
    s=dict(snapshot=str(ROOT),sources=sources,historical_source_refs=grammar['historical'],plans={'dev0':dict(metric_truth=str(truth),metric_truth_sha256=sha(truth))})
    row=dict(completed_steps=-1,new_points=0,feedback=[],seconds_per_step=.12,best_metrics=None)
    feedback=controller.ingest(g,s,row,jp,out)
    require(row['best_steps']==0 and row['best_source_result']==str(out/'RESULT.json'),'Best source is actual latest model at completed selected rung')
    m=read(out/'INNER_METRIC.json');actual=external_metric.metric(z['selection_y'],z['parent_prediction'])
    require(m['metrics']==actual,'Actual external canonical metric exact')
    worker_hash=sha(out/'RESULT.json');prediction_hash=sha(out/'prediction.npz');checkpoint_hash=sha(out/'checkpoint.pkl')
    # Altering external metric labels changes only metric outputs, never worker
    # inputs/result/checkpoint. This is a boundary test, not a performance probe.
    altered=g/'changed_metric_labels.npz';np.savez_compressed(altered,y=z['selection_y']*1.1,query_ids=z['query_ids'])
    packet=g/'changed_metric.json';save(packet,dict(scope='own_inner_only_external_metric',job=str(jp),truth=str(altered),truth_sha256=sha(altered),controls=grammar['historical']['dev0']))
    external_metric.run(packet);require(read(out/'INNER_METRIC.json')['metrics']!=actual,'Metric labels actually consumed only in metric process')
    require(sha(out/'RESULT.json')==worker_hash and sha(out/'prediction.npz')==prediction_hash and sha(out/'checkpoint.pkl')==checkpoint_hash,'Metric interpreter cannot change worker state')
    bad=g/'wrong_ids.npz';np.savez_compressed(bad,y=z['selection_y'],query_ids=z['query_ids'][::-1]);save(packet,dict(scope='own_inner_only_external_metric',job=str(jp),truth=str(bad),truth_sha256=sha(bad),controls=grammar['historical']['dev0']))
    try:external_metric.run(packet)
    except ValueError as e:require('IDs' in str(e),'Wrong-ID rejection reason')
    else:raise ValueError('Wrong metricIDs accepted')
    badjob=copy.deepcopy(job);badjob['selection']='forbidden_metadata';badpath=g/'badjob.json';save(badpath,badjob)
    save(packet,dict(scope='own_inner_only_external_metric',job=str(badpath),truth=str(truth),truth_sha256=sha(truth),controls=grammar['historical']['dev0']))
    try:external_metric.run(packet)
    except ValueError as e:require('label-blind' in str(e),'Query-bearing job rejection reason')
    else:raise ValueError('Query-bearing job accepted')
    # Restore the one valid metric receipt after tests; research jobs are absent.
    save(packet,dict(scope='own_inner_only_external_metric',job=str(jp),truth=str(truth),truth_sha256=sha(truth),controls=grammar['historical']['dev0']));external_metric.run(packet)
    checks=prepare.math_gate()+['actual_zero_worker_no_querytruth_or_optimizer_update','external_metric_exact_actual_T2_score',
        'best_source_references_completed_latest_model','metric_label_change_cannot_change_worker_model_or_checkpoint',
        'wrong_metricIDs_failclosed','query_truth_worker_packet_failclosed','four_actual_T2_forests_C063_sourcehash_ID_inner_only_control_gates']
    receipt=dict(passed=True,checks=checks,model_optimizer_updates=0,actual_control_worker_completed_steps=0,
        sources=sources,controller_test_source_sha256=sha(__file__),research_jobs_launched=0,
        external_metric_and_model_labels_physically_separate=True,elapsed_seconds=time.time()-started)
    save(ROOT/'CONTROLLER_TESTS.json',receipt);print(json.dumps(dict(passed=True,checks=len(checks),optimizer_updates=0,research_jobs_launched=0)))
if __name__=='__main__':run()
