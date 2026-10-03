"""Synthetic zero-update migration and strict worker/metric protocol checks."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import hashlib,json,shutil,subprocess,sys,tempfile,traceback
import numpy as np
import prepare
ROOT=Path(__file__).resolve().parent;PYTHON=r'D:\python\python.exe'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text('utf-8'))
def save(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
def require(v,m):
    if not v:raise ValueError(m)
def call(cmd,cwd):
    p=subprocess.run([PYTHON,'-X','utf8','-B']+cmd,cwd=cwd,capture_output=True,text=True,encoding='utf-8',creationflags=subprocess.CREATE_NO_WINDOW|subprocess.BELOW_NORMAL_PRIORITY_CLASS)
    require(p.returncode==0,p.stderr[-6000:]);return p
def main():
    sources=prepare.source_manifest();checks=[]
    def ok(n):checks.append(dict(name=n,passed=True))
    with tempfile.TemporaryDirectory(prefix='warm_support_protocol_') as tmp:
        root=Path(tmp);snapshot=root/'snapshot';snapshot.mkdir()
        for n in prepare.SOURCES:shutil.copyfile(ROOT/n,snapshot/n)
        proposal=read(ROOT/'PROPOSAL.json');old=root/'old_snapshot';old.mkdir()
        for n in ('model.py','adapter.py','common.py'):shutil.copyfile(Path(proposal['geometries'][0]['source_snapshot'])/n,old/n)
        # Fixture creation is in a distinct process with the original canonical adapter name.
        creator=root/'fixture.py';creator.write_text('''import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import sys,json,pickle,hashlib
from pathlib import Path
import numpy as np
sys.path.insert(0,sys.argv[1]);from adapter import create,configs;from model import state_hash
r=Path(sys.argv[2]);rng=np.random.default_rng(7);x=rng.normal(size=(156,24));q=rng.normal(size=(36,24))
for a in (x,q):a[:,21]=np.arange(len(a))%2+1;a[:,22]=np.arange(len(a))+100;a[:,23]=np.nan
y=np.column_stack([105+rng.random(156),120+rng.random(156)]);ids=np.arange(156);qi=np.arange(36)+500
np.savez_compressed(r/'data.npz',fit_x=x,fit_y=y,fit_ids=ids,query_x=q,query_ids=qi)
h=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
c=next(c for c in configs() if c['origin']=='absolute_time' and c['risk']=='rnc');m=create(c).bind_ids(ids,qi);binding=dict(data_sha256=h(r/'data.npz'),sources={n:h(Path(sys.argv[1])/n) for n in ('model.py','adapter.py','common.py')},stage='inner',fold='dev0',config=c,seed=20261003)
m.advance(x,y,1,selection=None,fixed=True,seed=20261003,checkpoint_path=r/'checkpoint.pkl',identity=binding)
(r/'model.pkl').write_bytes(pickle.dumps(m,protocol=5));np.savez_compressed(r/'prediction.npz',prediction=m.predict(q,qi),query_ids=qi)
capsule=pickle.loads((r/'checkpoint.pkl').read_bytes())
res=dict(stage='inner',fold='dev0',sources=binding['sources'],source_hashes=binding['sources'],config=c,seed=20261003,completed_steps=1,data_sha256=binding['data_sha256'],model_sha256=h(r/'model.pkl'),checkpoint_sha256=h(r/'checkpoint.pkl'),prediction_sha256=h(r/'prediction.npz'),latest_parameter_sha256=state_hash(m.net.state_dict()),preprocessing_sha256=m.pre.digest(),optimizer_tree_sha256=capsule['optimizer_tree_sha256'],rng_tree_sha256=capsule['rng_tree_sha256'])
(r/'RESULT.json').write_text(json.dumps(res),encoding='utf-8')
''',encoding='utf-8');parent=root/'parent';parent.mkdir();call([str(creator),str(old),str(parent)],old)
        pr=read(parent/'RESULT.json');warm=dict(checkpoint=str(parent/'checkpoint.pkl'),checkpoint_sha256=pr['checkpoint_sha256'],source_result=str(parent/'RESULT.json'),source_RESULT_sha256=sha(parent/'RESULT.json'),source_snapshot=str(old),sources=pr['sources'],base_step=1,model=str(parent/'model.pkl'),model_sha256=pr['model_sha256'],prediction=str(parent/'prediction.npz'),prediction_sha256=pr['prediction_sha256'],data_sha256=pr['data_sha256'],parameter_sha256=pr['latest_parameter_sha256'],preprocessing_sha256=pr['preprocessing_sha256'])
        sys.path.insert(0,str(snapshot));from adapter import configs
        import policy,controller,external_metric
        cs=root/'control_SESSION.json';save(cs,dict(snapshot=str(old),sources=pr['sources']))
        controls={n:dict(result=str(parent/'RESULT.json'),result_sha256=sha(parent/'RESULT.json'),prediction=str(parent/'prediction.npz'),prediction_sha256=pr['prediction_sha256'],source_session=str(cs),source_SESSION_sha256=sha(cs),model=str(parent/'model.pkl'),model_sha256=pr['model_sha256']) for n in ('T2','forest_time','forest_dual','C063')}
        qids=np.load(parent/'data.npz')['query_ids'];truth=root/'synthetic_metric.npz';np.savez_compressed(truth,y=np.column_stack([qids-500+101,np.full(36,121.)]),query_ids=qids)
        rows={}
        for cfg in configs():
            jid=cfg['id'];out=root/'results'/jid;j=dict(id=jid,fold='dev0',stage='inner',config=cfg,seed=20261003,data=str(parent/'data.npz'),data_sha256=pr['data_sha256'],snapshot=str(snapshot),sources=sources,warm_parent=warm,target_steps=0,additional_budget=2048,out=str(out));jp=root/(jid+'.json');save(jp,j)
            call([str(snapshot/'worker.py'),'--job',str(jp)],snapshot);r=read(out/'RESULT.json');require(r['base_RNC_step']==1 and r['additional_MAE_steps']==r['completed_steps']==0 and r['latest_parameter_sha256']==pr['latest_parameter_sha256'],'Counters and original encoder invariant at risk migration')
            rows[jid]=dict(id=jid,base_job=j,status='ready',completed_steps=-1,feedback=[],new_points=0,best_metrics=None,rungs=[0,64,256,1024,2048],created_order=len(rows))
            s=dict(snapshot=str(snapshot),sources=sources,plans={'dev0':dict(metric_truth=str(truth),metric_truth_sha256=sha(truth))},historical_source_refs={'dev0':controls})
            controller.ingest(root,s,rows[jid],jp,out)
            require(rows[jid]['best_steps']==0 and rows[jid]['base_RNC_step']==1 and rows[jid]['additional_MAE_steps']==0,'External selected source and new counter')
            resumed=dict(j,id=jid+'_resume0',out=str(root/'results'/(jid+'_resume0')),parent_checkpoint=r['checkpoint_path'],parent_checkpoint_sha256=r['checkpoint_sha256']);rjp=root/(jid+'_resume0.json');save(rjp,resumed);call([str(snapshot/'worker.py'),'--job',str(rjp)],snapshot);rr=read(Path(resumed['out'])/'RESULT.json')
            require(rr['latest_parameter_sha256']==r['latest_parameter_sha256'] and rr['optimizer_tree_sha256']==r['optimizer_tree_sha256'] and rr['rng_tree_sha256']==r['rng_tree_sha256'],'Strict new-risk zero-update capsule resume exact')
            controller.ingest(root,s,rows[jid],rjp,Path(resumed['out']));require(len(rows[jid]['feedback'])==1 and rows[jid]['last_adjacent']['gain']==0,'Actual external paired checkpoint feedback from unchanged resume')
        ok('both paired arms zero-update migration from actual canonical synthetic parent')
        ok('strict new-risk resume preserves params/AdamW/RNG and source identity')
        ok('two counters separate from original parent base step')
        ok('physical five-key worker input and Time NaN oldIron source isolation')
        ok('saved model exact and risk migration initial prediction byteexact')
        ok('independent metric actual source/control gate before synthetic own-inner truth')
        selected=dict(selected_rule='conditional_checkpoint',minimum_observation_steps=1024,maximum_steps=2048,minimum_gain=1e-4)
        row=next(iter(rows.values()));row['completed_steps']=1024;row['last_adjacent']=dict(gain=-.02,band=.001,lower=-.021,upper=-.019);row['last_vs_prior_incumbent']=dict(gain=-.03,band=.001,lower=-.031,upper=-.029)
        require(policy.decide(row,10000,selected)['action']=='stop','Actual paired decline stop')
        row['last_adjacent']=dict(gain=.001,band=.02,lower=-.019,upper=.021);require(policy.decide(row,10000,selected)['action']=='deepen','Actual uncertainty finite continuation')
        row['completed_steps']=256;require(policy.decide(row,10000,selected)['target_steps']==1024,'Warm minimum observation without old8192 grace')
        ok('real adjacent plus prior-best interval controls continue/stop after warm observation')
        state=dict(jobs=rows,events=[],completed_segments=4);s['policy_selection_sha256']='synthetic-source-bound-inherited-rule';controller.update_feedback(state,s);fm=state['feedback_model'];require(not fm['outer_or_official_reward_used'] and all(not v['unknown_arm_score_fabricated'] for v in fm['groups'].values()) and any(v['actual_feedback_count']>0 for v in fm['groups'].values()),'Actual checkpoint feedback enters saved Bayesian model; unknown arms never measured');policy.priority(row,fm,selected)
        ok('actual external feedback updates finite Bayesian branch priority')
        require(policy.decide(row,0,selected)['action']=='stop','Wall cost limit');ok('deadline and incumbent retained before extra budget')
        save(ROOT/'PROTOCOL_TESTS.json',dict(passed=True,status='passed',source_hashes=sources,checks=checks,checks_count=len(checks),synthetic_worker_processes=4,optimizer_updates=1,total_optimizer_updates=1,synthetic_parent_fixture_RNC_updates=1,warm_worker_optimizer_updates=0,actual_research_optimizer_updates=0,official_FIT_opened=False,actual_query_truth_opened=False,synthetic_query_truth_only_external_metric=True,source_frozen=False,actual_long_training_started=False))
    print('warm synthetic protocol passed '+str(len(checks)))
if __name__=='__main__':
    try:main()
    except Exception:save(ROOT/'PROTOCOL_TEST_FAILED_ATTEMPT.json',dict(traceback=traceback.format_exc(),synthetic_parent_fixture_setup_updates_at_most=1,warm_worker_optimizer_updates=0,official_FIT_opened=False,actual_query_truth_opened=False));raise
