"""One dev0 zero/own/joint engineering run; no outer targets or official score."""
import os,sys
sys.dont_write_bytecode=True
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import hashlib,importlib.util,json,pathlib,subprocess,time,traceback
import numpy as np
import torch
from teacher_adapter import HERE,STORE,DATA,read,save,sha,resource_gate,selective_targets,stage_binding,replay,module
import service_model_v2 as sm
torch.set_num_threads(1)

def compare(a,b):
    return dict(bitwise_equal=bool(np.array_equal(a,b)),max_abs_by_target=abs(a-b).max(0).tolist(),strict_1e_8=bool(np.allclose(a,b,rtol=0,atol=1e-8)))

def cold(model,x,pred,folder,tag):
    folder.mkdir(parents=True,exist_ok=True);path=folder/(tag+'.pt');model.save(path)
    same=sm.ServiceModel.load(path).predict(x)
    xp=folder/(tag+'_X.npy');np.save(xp,x);dest=folder/(tag+'_fresh.npy')
    proc=subprocess.run([sys.executable,'-X','utf8','-B',str(HERE/'actual_engineering_v2.py'),'--cold',str(path),str(xp),str(dest)],cwd=HERE,capture_output=True,text=True,encoding='utf-8')
    save(folder/(tag+'_PROCESS.json'),dict(returncode=proc.returncode,stdout=proc.stdout,stderr=proc.stderr))
    if proc.returncode:raise RuntimeError('fresh cold failed '+proc.stderr)
    fresh=np.load(dest)
    result=dict(model_path=str(path),model_sha256=sha(path),same_process=compare(pred,same),fresh_process=compare(pred,fresh),outer_targets_read=False)
    if not result['same_process']['strict_1e_8'] or not result['fresh_process']['strict_1e_8']:raise ValueError('cold graph drift')
    save(folder/(tag+'_COLD_REPORT.json'),result);return result

def anchor_replay(model,x):
    """Independent saved member reconstruction and physical mean; all57."""
    report=[]
    for branch,w in enumerate(model.worlds):
        iron,fixed=w.baseline.predict(x);expected=fixed.copy()
        seeds=[]
        for ordinal,(ck,src,e) in enumerate(zip(w.checkpoints,w.sources,w.binding['entries'])):
            import types
            s=types.ModuleType('_independent_physical_anchor');exec(compile(src,'<independent_physical_anchor>','exec'),s.__dict__)
            pred=replay(ck,s,x,model.names)
            expected+=e['coefficient']*pred;seeds.append(ck['seed'])
        actual=w.anchor(x)[1];err=float(abs(expected-actual).max())
        if err>1e-8:raise ValueError('complete19 physical anchor mismatch')
        report.append(dict(branch=branch,members=19,coefficient_sum=float(sum(w.coefficients)),actual_seeds=seeds,physical_anchor_max_abs=err,teacher_fit_hash=w.binding['teacher_fit_hash'],held_hash=w.binding['correction_calibration_hash'],shared_baseline_identity=w.binding['identity']))
    return report

def aggregate_teacher_construction():
    records=[]
    for stage in ('selection','refit'):
        p=STORE/('TEACHER_BUILD_REPORT_'+stage+'.json');r=read(p)
        if r['new_members']!=38 or r['stages']!=[stage]:raise ValueError('stage38 construction not complete')
        manifest=STORE/'teachers'/'dev0'/stage/'STAGE_MANIFEST.json'
        m=read(manifest)
        if m['status']!='COMPLETE_SAME_A_THREE_TIME_BRANCHES' or len(m['branches'])!=3:raise ValueError('stage manifest')
        records.append(dict(stage=stage,new_members=38,report_path=str(p),report_sha256=sha(p),manifest_path=str(manifest),manifest_sha256=sha(manifest)))
    out=dict(status='BOTH_STAGE38_CONSTRUCTION_REPORTS_AGGREGATED',new_members=76,records=records,dev0_only=True,dev1_ready=False,benefit_established=False)
    save(STORE/'ACTUAL_TEACHER_AGGREGATE_V2.json',out);return out

def run():
    resource=resource_gate();teacher=aggregate_teacher_construction()
    original=read(STORE/'ACTUAL_STUDENT_SOURCE_BINDING.json')
    for name,digest in original.items():
        if sha(HERE/name)!=digest:raise ValueError('v1 controls source changed '+name)
    control_report=read(STORE/'ACTUAL_ENGINEERING_REPORT.json')
    controls={}
    for arm in ('zero','own'):
        c=control_report['arms'][arm];p=STORE/'actual'/arm/'CURVES_AND_GRAPH_REPORT.json'
        if sha(c['cold']['model_path'])!=c['cold']['model_sha256']:raise ValueError('bound v1 control model drift')
        controls[arm]=dict(report_path=str(p),report_sha256=sha(p),model_path=c['cold']['model_path'],model_sha256=c['cold']['model_sha256'],selected_stage=c['selected_settings']['stage'],inner=c['selection_diagnostics'])
    ownfiles=['service_model_v2.py','exact_lad.py','actual_engineering_v2.py','parent_tangent.py','stage_binding.py','STORAGE_BINDING.json','INPUT_BINDINGS.json','REFERENCE_BINDINGS.json','VALIDATED_WORLD_BINDINGS.json','teacher_adapter.py']
    source_hashes={n:sha(HERE/n) for n in ownfiles};save(STORE/'ACTUAL_STUDENT_SOURCE_BINDING_V2.json',source_hashes)
    dataset=DATA/'dataset.npz'
    with np.load(dataset,allow_pickle=False) as z:x=z['X'].astype(float);names=z['names'].tolist()
    with np.load(DATA/'parents_w07/dev0/predictions.npz',allow_pickle=False) as z:
        indices={k:z[k].astype(int) for k in ('selection_train_idx','selection_valid_idx','train_idx','valid_idx')}
    a,b,tr,va=[indices[k] for k in ('selection_train_idx','selection_valid_idx','train_idx','valid_idx')]
    y=selective_targets(dataset,len(x),tr.tolist())
    if not np.isnan(y[va]).all():raise ValueError('outer targets decoded')
    parents={k:None for k in ('selection_train_oof','selection_valid_pred','train_oof','valid_pred')}
    warm={s:dict(fit_idx=f.tolist(),query_idx=q.tolist(),entries=[]) for s,f,q in [('selection',a,b),('refit',tr,va)]}
    workerpath=HERE.parent/'worker_template.py';spec=importlib.util.spec_from_file_location('_newroot_worker_abi',workerpath);worker=importlib.util.module_from_spec(spec);spec.loader.exec_module(worker)
    tick=time.monotonic();last=tick;minfree=resource['available_ram_gib']
    output=dict(status='ACTUAL_ENGINEERING_V2_STARTED',bound_v1_controls=controls,controls_retrained=False,component_semantics='signed intermediate components; positive final output only',teacher_construction=teacher,source_files=source_hashes,worker_sha256=sha(workerpath),
        dataset_sha256=sha(dataset),outer_labels_decoded=False,outer_labels_scored=False,dev0_only=True,dev1_ready=False,arms={},initial_resource=resource,benefit_established=False)
    save(STORE/'ACTUAL_ENGINEERING_REPORT_V2.json',output)
    def reserve():
        nonlocal last,minfree
        now=time.monotonic()
        # Gate reads own resources without controlling any other process.
        if now-last>=60:
            gate=resource_gate();minfree=min(minfree,gate['available_ram_gib']);last=now
            print(json.dumps(dict(phase='actual_engineering_alive',elapsed_seconds=now-tick,min_available_ram_gib=minfree)),flush=True)
    for arm in ('joint',):
        resource_gate();start=time.monotonic()
        selected,final=worker.learning_calls(sm,dict(arm=arm),x,y,parents,names,indices,261003,warm,callback=reserve)
        if not np.isnan(y[va]).all():raise ValueError('outer target corruption')
        folder=STORE/'actual_v2'/arm
        branch_states=[dict(branch=i,beta_l2=float(np.linalg.norm(w.beta)),rms=w.rms.tolist(),mean_Time=w.mean_time,teacher_fit_hash=w.binding['teacher_fit_hash'],calibration_hash=w.binding['correction_calibration_hash'],member_count=len(w.checkpoints)) for i,w in enumerate(final['model'].worlds)]
        C=stage_binding('refit')['correction_calibration_idx'];lookup={r:i for i,r in enumerate(tr.tolist())};loc=[lookup[r] for r in C]
        actual_C_pred=final['model'].predict(x[tr][loc])[:,1]
        accepted_C_risk=float(abs(actual_C_pred-y[np.asarray(C),1]).sum()/y[np.asarray(C),1].sum())
        zeroiron=final['model'].zero_prediction(x[va])[:,0]
        if not np.array_equal(final['prediction'][:,0],zeroiron):raise ValueError('Iron changed')
        qanchor,qraw=sm.geometry(final['model'].worlds,x[va],any(np.any(w.beta) for w in final['model'].worlds))
        components=np.column_stack([sm.signed_component_time(w,qanchor[:,i],qraw[:,i] if qraw is not None else np.zeros((len(va),32))) for i,w in enumerate(final['model'].worlds)])
        if not np.isfinite(components).all() or (components.mean(1)<=0).any():raise FloatingPointError('invalid final query serving')
        report=dict(status='ACTUAL_JOINT_V2_ENGINEERING_PASS_NOT_GAIN',signed_query_component_nonpositive_counts=(components<=0).sum(0).tolist(),signed_query_component_minima=components.min(0).tolist(),final_query_minimum=float(components.mean(1).min()),seconds=time.monotonic()-start,selected_settings=selected['selected_settings'],selection_curves=selected['curves'],refit_curves=final['curves'],
            selection_diagnostics=selected['diagnostics'],refit_diagnostics=final['diagnostics'],accepted_refit_C_WMAPE=accepted_C_risk,
            branch_states=branch_states,selection_complete19_anchor_replay=anchor_replay(selected['model'],x[b[:4]]),refit_complete19_anchor_replay=anchor_replay(final['model'],x[va[:4]]),
            unchanged_Iron_bitwise=True,outer_targets_used=False,outer_scored=False,independent_full_baseline_groups=False,
            cold=cold(final['model'],x[va],final['prediction'],folder,'selected_refit'))
        save(folder/'CURVES_AND_GRAPH_REPORT.json',report)
        output['arms'][arm]=report;output['elapsed_seconds']=time.monotonic()-tick;output['min_available_ram_gib']=minfree;save(STORE/'ACTUAL_ENGINEERING_REPORT_V2.json',output)
        print(json.dumps(dict(arm=arm,status=report['status'],selected_stage=selected['selected_settings']['stage'],inner=selected['diagnostics'],seconds=report['seconds'])),flush=True)
    for n,digest in source_hashes.items():
        if sha(HERE/n)!=digest:raise ValueError('student source changed while actual run '+n)
    output['status']='ACTUAL_DEV0_JOINT_V2_ENGINEERING_PASS_PENDING_ROOT_REVIEW';save(STORE/'ACTUAL_ENGINEERING_REPORT_V2.json',output)

if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--cold':
        _,_,path,xpath,dest=sys.argv
        if STORE not in pathlib.Path(dest).resolve().parents:raise ValueError('cold output outside own store')
        np.save(dest,sm.ServiceModel.load(path).predict(np.load(xpath)))
    else:
        try:run()
        except Exception as exc:
            failure=dict(status='INVALID_ENGINEERING_FAIL_CLOSED',error_type=type(exc).__name__,error=str(exc),traceback=traceback.format_exc(),outer_labels_scored=False,benefit_established=False)
            if hasattr(exc,'certificate'):failure['certificate']=exc.certificate
            save(STORE/'ACTUAL_ENGINEERING_ERROR_V2.json',failure);raise
