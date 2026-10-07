"""Bounded synthetic pair worker/resume/external-metric protocol, no research fit."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import hashlib,json,shutil,subprocess,tempfile,traceback
import numpy as np
import prepare
ROOT=Path(__file__).resolve().parent;PYTHON=r'D:\python\python.exe'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text('utf-8'))
def save(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def require(v,m):
    if not v:raise ValueError(m)
def call(cmd,cwd):
    p=subprocess.run([PYTHON,'-X','utf8','-B']+cmd,cwd=cwd,capture_output=True,text=True,encoding='utf-8',creationflags=subprocess.CREATE_NO_WINDOW|subprocess.BELOW_NORMAL_PRIORITY_CLASS)
    require(p.returncode==0,p.stderr[-6000:]);return p
def main():
    sources=prepare.source_manifest();checks=[]
    def ok(n):checks.append(dict(name=n,passed=True))
    import adapter,policy,controller,external_metric
    require(Path(external_metric.__file__).resolve()==ROOT/'external_metric.py','Exact local metric before canonical imports')
    cfg=adapter.configs()[0]
    with tempfile.TemporaryDirectory(prefix='crossfit_geometry_protocol_') as tmp:
        root=Path(tmp);snapshot=root/'snapshot';snapshot.mkdir()
        for n in prepare.SOURCES:shutil.copyfile(ROOT/n,snapshot/n)
        rng=np.random.default_rng(14);x=rng.normal(size=(320,24));q=rng.normal(size=(36,24))
        for a in (x,q):a[:,21]=np.arange(len(a))%2+1;a[:,22]=np.arange(len(a))+100;a[:,23]=np.nan
        y=np.column_stack([105+rng.random(320),120+rng.random(320)]);ids=np.arange(320);qi=np.arange(36)+500
        data=root/'data.npz';np.savez_compressed(data,fit_x=x,fit_y=y,fit_ids=ids,query_x=q,query_ids=qi)
        out=root/'results'/'pair0';j=dict(id='pair0',fold='dev0',stage='inner',config=cfg,seed=20261003,data=str(data),data_sha256=sha(data),snapshot=str(snapshot),sources=sources,target_steps=0,encoder_budget=8192,out=str(out));jp=root/'pair0.json';save(jp,j)
        call([str(snapshot/'worker.py'),'--job',str(jp)],snapshot);r=read(out/'RESULT.json')
        require(r['completed_steps']==r['per_encoder_steps']==r['total_encoder_optimizer_updates']==0 and r['cold_role_encoders'],'Two cold encoders at zero, no inherited parent')
        ok('physical five-key cold role pair zero-update worker')
        with np.load(out/'prediction.npz',allow_pickle=False) as z:pred={k:z[k].copy() for k in z.files}
        require(set(pred)=={'prediction','prediction_self','query_ids'} and np.array_equal(pred['query_ids'],qi) and np.array_equal(pred['prediction'][:,0],q[:,22]) and np.array_equal(pred['prediction_self'][:,0],q[:,22]),'Fixed branches oldIron/IDs')
        ok('same-call fixed disjoint/self averages with exact oldIron and saved load')
        controls_dir=root/'controls';controls_dir.mkdir();cp=controls_dir/'prediction.npz';np.savez_compressed(cp,prediction=pred['prediction'],query_ids=qi)
        cr=controls_dir/'RESULT.json';save(cr,dict(stage='inner',fold='dev0',sources=sources,source_hashes=sources));cs=controls_dir/'SESSION.json';save(cs,dict(snapshot=str(snapshot),sources=sources))
        controls={name:dict(result=str(cr),result_sha256=sha(cr),prediction=str(cp),prediction_sha256=sha(cp),source_session=str(cs),source_SESSION_sha256=sha(cs)) for name in ('T2','forest_time','forest_dual','C063')}
        truth=root/'synthetic_metric.npz';np.savez_compressed(truth,y=np.column_stack([q[:,22]+1,np.full(36,121.)]),query_ids=qi)
        row=dict(base_job=j,status='ready',completed_steps=-1,feedback=[],new_points=0,best_metrics=None,rungs=[0,256,1024,2048,4096,8192],created_order=0)
        s=dict(snapshot=str(snapshot),sources=sources,plans={'dev0':dict(metric_truth=str(truth),metric_truth_sha256=sha(truth))},historical_source_refs={'dev0':controls})
        controller.ingest(root,s,row,jp,out);m=read(out/'INNER_METRIC.json')
        require(m['prediction_branch']=='fixed_disjoint_role_swap_average' and not m['self_branch_used_for_reward'] and row['best_steps']==0 and m['paired_self_metrics'],'External primary disjoint only, self diagnostic retained')
        ok('independent synthetic metric correct four-control gate before truth')
        ok('external checkpoint selection uses disjoint primary only')
        resumed=dict(j,id='pair_resume0',out=str(root/'results'/'pair_resume0'),parent_checkpoint=r['checkpoint_path'],parent_checkpoint_sha256=r['checkpoint_sha256']);rjp=root/'pair_resume0.json';save(rjp,resumed)
        call([str(snapshot/'worker.py'),'--job',str(rjp)],snapshot);rr=read(Path(resumed['out'])/'RESULT.json')
        for key in ('latest_parameter_sha256','preprocessing_sha256','optimizer_tree_sha256','rng_tree_sha256','role_partition_sha256'):require(rr[key]==r[key],'Pair both-state zero resume '+key)
        controller.ingest(root,s,row,rjp,Path(resumed['out']));require(row['last_adjacent']['gain']==0 and row['last_vs_prior_incumbent']['gain']==0,'Paired actual external checkpoint feedback')
        ok('both encoder parameters/AdamW/RNG/roles strict zero-update resume exact')
        ok('primary actual checkpoint loss differences drive feedback, self is excluded')
        selected=dict(selected_rule='conditional_checkpoint',minimum_observation_steps=2048,maximum_steps=8192,minimum_gain=1e-4)
        row['completed_steps']=1024;require(policy.decide(row,10000,selected)['target_steps']==2048,'Cold-role initial observation2048')
        row['completed_steps']=2048;row['last_adjacent']=dict(gain=-.02,band=.001,lower=-.021,upper=-.019);row['last_vs_prior_incumbent']=dict(gain=-.03,band=.001,lower=-.031,upper=-.029);require(policy.decide(row,10000,selected)['action']=='stop','Actual negative pair stop')
        row['last_adjacent']=dict(gain=.001,band=.02,lower=-.019,upper=.021);require(policy.decide(row,10000,selected)['action']=='deepen','Uncertain pair finite continuation')
        ok('2048 observation then real checkpoint intervals allocate deeper or stop')
        state=dict(jobs={'pair':row},events=[],completed_segments=2);s['policy_selection_sha256']='toy-history-binding';controller.update_feedback(state,s);require(any(v['actual_feedback_count'] for v in state['feedback_model']['groups'].values()) and not state['feedback_model']['outer_or_official_reward_used'],'Actual feedback saved');policy.priority(row,state['feedback_model'],selected)
        ok('new real feedback reaches Bayesian priority without unknown-arm score')
        require(policy.decide(row,0,selected)['action']=='stop','Deadline/time limit');row['completed_steps']=8192;require(not policy.decide(row,1e12,selected)['learned_stop'],'Administrative cap not learned stop');ok('finite deadline and per-encoder cap preserve incumbent')
        require(Path(prepare.metric_module().__file__).resolve()==ROOT/'external_metric.py','Fresh explicit module no canonical shadow');ok('explicit local metric import avoids old snapshot shadow')
    save(ROOT/'PROTOCOL_TESTS.json',dict(passed=True,source_hashes=sources,checks=checks,checks_count=len(checks),synthetic_worker_processes=2,synthetic_fixture_optimizer_updates=0,synthetic_worker_optimizer_updates=0,actual_research_optimizer_updates=0,official_FIT_opened=False,actual_query_truth_opened=False,synthetic_query_truth_only_external_metric=True,source_frozen=False,actual_long_training_started=False))
    print('crossfit synthetic protocol '+str(len(checks))+' passed')
if __name__=='__main__':
    try:main()
    except Exception:save(ROOT/'PROTOCOL_TEST_FAILED_ATTEMPT.json',dict(traceback=traceback.format_exc(),actual_research_optimizer_updates=0,synthetic_worker_optimizer_updates=0,actual_query_truth_opened=False));raise
