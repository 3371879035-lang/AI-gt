"""Synthetic zero-update worker/metric and real-source dispatch contracts only."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import copy,hashlib,json,pickle,subprocess,time,traceback
import numpy as np
import torch
from prepare import SOURCE_NAMES,sha,read,write
from adapter import configs,RUNG_POINTS
from controller import ingest,update_feedback,object_sha
from external_metric import run as score,validate_controls
from policy import decide,priority,fit_feedback
from resource_gate import IdentityReadUncertain
ROOT=Path(__file__).resolve().parent
PYTHON=r'D:\python\python.exe'
def check(x,m):
    if not x:raise AssertionError(m)
def rejected(fn):
    try:fn()
    except (ValueError,KeyError):return True
    return False
def main():
    torch.set_num_threads(1);out=ROOT/'engineering_engine_gate_v2';check(not out.exists(),'Preserve prior protocol-gate evidence; use a new explicit repair directory if needed');out.mkdir()
    sources={n:sha(ROOT/n) for n in SOURCE_NAMES};checks=[];started=time.monotonic()
    def note(name,condition=True):check(condition,name);checks.append(dict(name=name,passed=True))
    try:
        cfgs=configs();note('six_fixed_graph_risk_origin_pairs_truthful_label_space',len(cfgs)==6 and len({(c['risk'],c['origin']) for c in cfgs})==6 and {c['label_space'] for c in cfgs}=={'residual_time','absolute_time','absolute_dual'})
        note('same_seed_no_risk_config_ID_seed_derivation',all(c['lr']==.001 and c['temperature']==2. and c['checkpoints']==RUNG_POINTS for c in cfgs))
        rng=np.random.default_rng(9873);x=rng.normal(size=(24,24));x[:,21]=np.arange(24)%2+1;x[:,22]=100.+rng.normal(size=24);x[:,23]=50.+rng.normal(size=24)
        fit_y=np.column_stack([100.+rng.normal(size=24),50.+rng.normal(size=24)]);q=x[:6].copy();q[:,:21]+=.1;q[:,22:24]=np.nan;x[:,22:24]=np.nan
        data=out/'toy_blind.npz';np.savez_compressed(data,fit_x=x,fit_y=fit_y,fit_ids=np.arange(24),query_x=q,query_ids=np.arange(100,106))
        truth=out/'toy_metric_only.npz';y=np.column_stack([100.+rng.normal(size=6),50.+rng.normal(size=6)]);np.savez_compressed(truth,y=y,query_ids=np.arange(100,106))
        cfg=next(c for c in cfgs if c['origin']=='dual' and c['risk']=='literal_mae');resultdir=out/'worker0'
        job=dict(id='synthetic_protocol_only_zero_update',stage='inner',fold='dev0',config=cfg,seed=20261003,sources=sources,snapshot=str(ROOT),data=str(data),data_sha256=sha(data),target_steps=0,out=str(resultdir),resource_threads=1)
        jp=out/'toy_job.json';write(jp,job)
        p=subprocess.run([PYTHON,'-X','utf8','-B',str(ROOT/'worker.py'),'--job',str(jp)],capture_output=True,text=True,encoding='utf-8',creationflags=subprocess.CREATE_NO_WINDOW|subprocess.BELOW_NORMAL_PRIORITY_CLASS)
        check(p.returncode==0,'Zero-update physical blind worker '+p.stderr);r=read(resultdir/'RESULT.json')
        note('real_zero_update_worker_physical_five_key_query_truth_absence',r['completed_steps']==0 and r['worker_query_truth_physically_absent'] and not r['query_labels_in_optimizer'] and r['prediction_branch']=='literal_lawful_FIT_values')
        note('zero_optimizer_events_and_true_checkpoint_state_schema',read(resultdir/'STAGES.json')==[])
        pk=pickle.loads((resultdir/'checkpoint.pkl').read_bytes());note('checkpoint_has_model_AdamW_NumPy_Torch_rng_actual_source',set(('model','optimizer','numpy_rng','torch_rng','identity','parameter_sha256','optimizer_tree_sha256','rng_tree_sha256'))<=set(pk) and not pk['optimizer']['state'])
        note('directdual_physical_NaN_parent_slots_and_finite_saved_forward',np.isnan(x[:,22:24]).all() and np.isfinite(np.load(resultdir/'prediction.npz')['prediction']).all() and r['save_load_exact'])
        controlphase=out/'synthetic_controls';snap=controlphase/'snapshot';snap.mkdir(parents=True);(snap/'toy_source.py').write_text('# Synthetic protocol fixture, no research score or trained weights.\n',encoding='utf-8');cs={'toy_source.py':sha(snap/'toy_source.py')};write(controlphase/'SESSION.json',dict(snapshot=str(snap),sources=cs,synthetic_protocol_only=True));controls={}
        for name in ('T2','forest_time','forest_dual','C063'):
            cdir=controlphase/'results'/name;cdir.mkdir(parents=True);cp=cdir/'prediction.npz';np.savez_compressed(cp,prediction=np.tile(fit_y.mean(0),(6,1)),query_ids=np.arange(100,106),**({'parent':np.tile(fit_y.mean(0),(6,1))} if name=='C063' else {}))
            cr=dict(stage='inner',fold='dev0',synthetic_protocol_only=True,**({'source_hashes':cs} if name=='C063' else {'sources':cs}));write(cdir/'RESULT.json',cr)
            controls[name]=dict(result=str(cdir/'RESULT.json'),result_sha256=sha(cdir/'RESULT.json'),prediction=str(cp),prediction_sha256=sha(cp),**({'source_hashes':cs} if name=='C063' else {}))
        packet=out/'toy_metric_job.json';write(packet,dict(scope='own_inner_only_external_metric',job=str(jp),truth=str(truth),truth_sha256=sha(truth),controls=controls));m=score(packet)
        note('independent_metric_only_opens_synthetic_labels_after_artifact_control_gate',not m['outer_truth_opened'] and m['worker_model_optimizer_not_updated'] and m['baseline_from_hash_bound_control_prediction'])
        note('metric_T2_control_prediction_not_NaN_blind_parent_slots',np.isfinite(m['actual_local_T2']['score']))
        modelhash=sha(resultdir/'model.pkl');predhash=sha(resultdir/'prediction.npz');base=m['metrics']['score']
        altered=out/'toy_metric_labels_altered.npz';np.savez_compressed(altered,y=y+3.,query_ids=np.arange(100,106));ap=out/'toy_metric_job_altered.json';mp=read(packet);mp.update(truth=str(altered),truth_sha256=sha(altered));write(ap,mp);changed=score(ap)
        note('label_perturbation_changes_only_external_metric_not_worker_artifacts',base!=changed['metrics']['score'] and sha(resultdir/'model.pkl')==modelhash and sha(resultdir/'prediction.npz')==predhash)
        badtruth=out/'toy_wrong_IDs.npz';np.savez_compressed(badtruth,y=y,query_ids=np.arange(200,206));mp.update(truth=str(badtruth),truth_sha256=sha(badtruth));bp=out/'toy_bad_metric_job.json';write(bp,mp)
        note('wrong_actual_metric_IDs_fail_closed',rejected(lambda:score(bp)))
        badcontrols=copy.deepcopy(controls);badcontrols['T2']['prediction_sha256']='0'*64
        note('wrong_registered_control_hash_fail_closed_before_labels',rejected(lambda:validate_controls(badcontrols,'dev0',np.arange(100,106))))
        savedr=read(resultdir/'RESULT.json');wrongr=dict(savedr,prediction_branch='trainable_nonliteral_value');write(resultdir/'RESULT.json',wrongr)
        note('nonliteral_prediction_branch_cannot_earn_policy_reward',rejected(lambda:score(packet)));write(resultdir/'RESULT.json',savedr)
        s=dict(snapshot=str(ROOT),sources=sources,plans={'dev0':dict(metric_truth=str(truth),metric_truth_sha256=sha(truth))},historical_source_refs={'dev0':controls},policy_selection=read(ROOT/'HISTORY_POLICY_SELECTION.json'),policy_selection_sha256=sha(ROOT/'HISTORY_POLICY_SELECTION.json'))
        chain=dict(base_job=job,status='ready',completed_steps=-1,rungs=RUNG_POINTS,seconds_per_step=.1,new_points=0,feedback=[],created_order=0,best_metrics=None)
        fb=ingest(out,s,chain,jp,resultdir);state=dict(jobs={'toy':chain},events=[],completed_segments=1);update_feedback(state,s)
        note('actual_zero_worker_external_metric_ingest_selects_true_best_source',chain['best_source_result']==str(resultdir/'RESULT.json') and chain['best_steps']==0 and fb['FIT_risk_not_used_as_reward'])
        note('each_metric_ingest_updates_serializable_actual_feedback_model_source_selection',state['feedback_policy_selection_sha256']==s['policy_selection_sha256'] and state['feedback_model_sha256']==object_sha(state['feedback_model']))
        none=fit_feedback([dict(base_job=job,feedback=[],completed_steps=0)]);note('unknown_new_group_prior_only_no_score_fabrication',next(iter(none['groups'].values()))['actual_feedback_count']==0)
        row=dict(base_job=job,completed_steps=4096,rungs=RUNG_POINTS,seconds_per_step=.001,last_adjacent=dict(gain=-1.,band=0.,lower=-1.,upper=-1.),last_vs_prior_incumbent=dict(gain=-1.,band=0.,lower=-1.,upper=-1.))
        note('selected_historical_rule_cold8192_grace_runtime_decide',decide(row,1e6,policy=s['policy_selection'])['action']!='stop');row['completed_steps']=8192
        note('immutable_selected_rule_changes_real_dispatch_vs_static',decide(row,1e6,policy=s['policy_selection'])['action']=='stop' and decide(row,1e6,policy=dict(s['policy_selection'],selected_rule='static_observed'))['action']=='deepen')
        positive=dict(gain=.05,band=.001,lower=.049,upper=.051,RESULT_sha256='synthetic_only',INNER_METRIC_sha256='synthetic_only',completed_steps=8192,previous_steps=6144)
        neg=dict(positive,gain=-.05,lower=-.051,upper=-.049);good=dict(row,feedback=[positive],created_order=0);bad=dict(row,feedback=[neg],created_order=1)
        model=fit_feedback([good,bad]);note('actual_feedback_priority_is_called_with_bound_model_and_policy',priority(good,fit_feedback([good]),s['policy_selection'])>priority(bad,fit_feedback([bad]),s['policy_selection']))
        source=(ROOT/'controller.py').read_text(encoding='utf-8')
        note('STOP_and_deadline_rechecked_inside_start_transaction',source.index("if(root/'STOP').exists() or time.time()>=deadline:stopping=True;break")<source.index('proc=subprocess.Popen'))
        note('resource_identity_unknown_not_coerced_dead_or_other_process_enumerated','IdentityReadUncertain' in (ROOT/'resource_gate.py').read_text() and 'process_iter' not in source)
        write(ROOT/'ENGINE_TESTS.json',dict(passed=True,checks_count=len(checks),checks=checks,sources=sources,test_source_sha256=sha(__file__),model_optimizer_updates=0,
            synthetic_zero_update_worker_processes=1,synthetic_labels_only=True,official_FIT_optimizer_updates=0,own_inner_or_outer_truth_opened=False,
            selection_rule_sha256=sha(ROOT/'HISTORY_POLICY_SELECTION.json'),source_freeze_started=False,long_research_started=False,elapsed_seconds=time.monotonic()-started))
        print(json.dumps(dict(passed=True,checks=len(checks),optimizer_updates=0),ensure_ascii=False))
    except Exception:
        write(out/'FAILED.json',dict(traceback=traceback.format_exc(),checks=checks,optimizer_updates=0));raise
if __name__=='__main__':main()
