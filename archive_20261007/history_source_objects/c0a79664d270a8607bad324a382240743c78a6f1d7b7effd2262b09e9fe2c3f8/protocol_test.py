"""Three synthetic zero-update jobs; no official FIT or validation labels opened."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import hashlib,json,pickle,shutil,subprocess,sys,tempfile,traceback
import numpy as np
import torch
import prepare
ROOT=Path(__file__).resolve().parent
PYTHON=r'D:\python\python.exe'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text('utf-8'))
def save(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
def require(v,m):
    if not v:raise ValueError(m)
def expected_failure(call):
    try:call()
    except (ValueError,FileNotFoundError):return True
    raise AssertionError('Expected fail-closed protocol gate')
def main():
    sources=prepare.source_manifest();checks=[]
    def passed(name):checks.append(dict(name=name,passed=True))
    with tempfile.TemporaryDirectory(prefix='response_protocol_') as tmp:
        root=Path(tmp);snapshot=root/'snapshot';snapshot.mkdir()
        for n,p in prepare.source_paths().items():shutil.copyfile(p,snapshot/n)
        sys.path.insert(0,str(snapshot))
        from adapter import create,configs
        from model import state_hash
        import external_metric as em
        import worker
        canonical={n:sources[n] for n in ('adapter.py','model.py','common.py')}
        cs=root/'control_SESSION.json';save(cs,dict(snapshot=str(snapshot),sources=canonical));plans={}
        for fi in range(3):
            fold='dev'+str(fi);rng=np.random.default_rng(91+fi);x=rng.normal(size=(20,24));qx=rng.normal(size=(7,24))
            for a in (x,qx):a[:,21]=np.arange(len(a))%2+1;a[:,22]=100+np.arange(len(a));a[:,23]=np.nan
            y=np.column_stack([105+rng.random(20),120+rng.random(20)]);ids=np.arange(20)+fi*100;qids=np.arange(7)+50+fi*100
            data=root/(fold+'.npz');np.savez_compressed(data,fit_x=x,fit_y=y,fit_ids=ids,query_x=qx,query_ids=qids)
            cfg=next(c for c in configs() if c['origin']=='absolute_time' and c['risk']=='rnc');m=create(cfg).bind_ids(ids,qids).initialize(x,y,20261003);m.record(0)
            old=root/'historical'/fold;old.mkdir(parents=True);mp=old/'model.pkl';mp.write_bytes(pickle.dumps(m,protocol=5));cp=old/'checkpoint.pkl';cp.write_bytes(b'synthetic-zero-update-checkpoint')
            pred=m.predict(qx,qids);pp=old/'prediction.npz';np.savez_compressed(pp,prediction=pred,query_ids=qids)
            rp=old/'RESULT.json';r=dict(stage='inner',fold=fold,sources=canonical,source_hashes=canonical,config=cfg,completed_steps=0,data_sha256=sha(data),model_sha256=sha(mp),checkpoint_sha256=sha(cp),prediction_sha256=sha(pp),latest_parameter_sha256=state_hash(m.net.state_dict()),preprocessing_sha256=m.pre.digest());save(rp,r)
            g=dict(fold=fold,encoder_step=0,source_result=str(rp),source_RESULT_sha256=sha(rp),source_snapshot=str(snapshot),source_hashes=canonical,config=cfg,model=str(mp),model_sha256=sha(mp),checkpoint=str(cp),checkpoint_sha256=sha(cp),prediction=str(pp),prediction_sha256=sha(pp),data=str(data),data_sha256=sha(data),parameter_sha256=r['latest_parameter_sha256'],preprocessing_sha256=r['preprocessing_sha256'])
            out=root/'results'/fold;j=dict(id='toy_'+fold,fold=fold,stage='inner',snapshot=str(snapshot),sources=sources,data=str(data),data_sha256=sha(data),geometry=g,out=str(out));jp=root/'jobs'/(fold+'.json');save(jp,j)
            proc=subprocess.run([PYTHON,'-X','utf8','-B',str(snapshot/'worker.py'),'--job',str(jp)],cwd=snapshot,capture_output=True,text=True,encoding='utf-8',creationflags=subprocess.CREATE_NO_WINDOW|subprocess.BELOW_NORMAL_PRIORITY_CLASS)
            require(proc.returncode==0,'Synthetic worker '+fold+' '+proc.stderr[-5000:]);wr=read(out/'RESULT.json');require(wr['encoder_optimizer_updates']==wr['response_optimizer_updates']==0 and not wr['query_labels_in_worker'] and wr['saved_head_fresh_load_exact'] and wr['constant_actual_prediction_byteexact'],'Zero-update complete source protocol')
            truth=root/(fold+'_metric.npz');np.savez_compressed(truth,y=np.column_stack([qx[:,22]+1,np.full(7,121.)]),query_ids=qids)
            controls={name:dict(result=str(rp),result_sha256=sha(rp),prediction=str(pp),prediction_sha256=sha(pp),source_session=str(cs),source_SESSION_sha256=sha(cs),model=str(mp),model_sha256=sha(mp)) for name in ('T2','forest_time','forest_dual','C063')}
            plans[fold]=dict(job=str(jp),job_sha256=sha(jp),metric_truth=str(truth),metric_truth_sha256=sha(truth),controls=controls)
        passed('three zero-update five-key worker/source/model/cache/head protocols')
        passed('canonical modules relocation and constant existing-prediction byteexact')
        passed('saved fresh head and encoder inference exact with oldIron and NaN Timeparent')
        s=dict(scope='own_inner_only_fixed_geometry_response_diagnostic',snapshot=str(snapshot),sources=sources,plans=plans,run_dir=str(root),encoder_optimizer_updates=0,response_optimizer_updates=0,historical_priority_path=str(root/'priority.json'))
        save(root/'priority.json',dict(fixed=True));s['historical_priority_sha256']=sha(root/'priority.json')
        em.validate_batch(s);passed('all three complete plus twelve source-bound controls gate')
        missing=root/'results'/'dev2'/'RESULT.json';keep=missing.with_suffix('.saved');missing.rename(keep)
        expected_failure(lambda:em.validate_batch(s));keep.rename(missing);passed('incomplete batch denies metric before synthetic truth')
        bad=json.loads(json.dumps(s));bad['plans']['dev0']['controls']['C063']['prediction_sha256']='0'*64;expected_failure(lambda:em.validate_batch(bad));passed('actual control hash mutation fails closed')
        first=read(plans['dev0']['job']);forbidden=dict(first,selection_truth='not permitted');expected_failure(lambda:worker.source_gate(forbidden));passed('worker truth path rejected physically')
        mutated=json.loads(json.dumps(s));mutated['sources']['worker.py']='0'*64;expected_failure(lambda:em.validate_batch(mutated));passed('source mutation fails closed')
        import controller
        controller.verify(s);passed('controller and preparation field contract exact')
        sp=root/'SESSION.json';save(sp,s);proc=subprocess.run([PYTHON,'-X','utf8','-B',str(snapshot/'external_metric.py'),'--session',str(sp)],cwd=snapshot,capture_output=True,text=True,encoding='utf-8',creationflags=subprocess.CREATE_NO_WINDOW|subprocess.BELOW_NORMAL_PRIORITY_CLASS)
        require(proc.returncode==0,'Independent synthetic metric '+proc.stderr[-4000:]);mr=read(root/'METRIC_REVIEW.json');require(len(mr['rows'])==3 and mr['all_three_artifacts_and12_controls_gated_before_truth'] and not mr['model_or_optimizer_updated'],'Independent metric scope')
        passed('independent process metrics after all-artifact control gate only')
        expected_failure(lambda:em.run(sp));passed('completed metric batch cannot rerun')
        save(ROOT/'PROTOCOL_TESTS.json',dict(passed=True,status='passed',source_hashes=sources,checks=checks,checks_count=len(checks),synthetic_worker_processes=3,optimizer_updates=0,official_FIT_opened=False,actual_query_truth_opened=False,synthetic_query_truth_only_in_external_metric=True,production_freeze=False,actual_jobs_launched=False))
    print('protocol synthetic checks passed '+str(len(checks)))
if __name__=='__main__':
    try:main()
    except Exception:
        save(ROOT/'PROTOCOL_TEST_FAILED_ATTEMPT.json',dict(traceback=traceback.format_exc(),optimizer_updates=0,official_FIT_opened=False,actual_query_truth_opened=False));raise
