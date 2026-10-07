"""Independent read-only audit of completed minimal matched C063 controls.

No fit/optimizer functions are called. Private arrays remain in memory; reports
contain counts, hashes, metrics and recipe-level evidence only.
"""
from pathlib import Path
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import ast,hashlib,importlib.util,json,sys,time,traceback

ROOT=Path(__file__).resolve().parent/'matched_control'
AUDIT=ROOT/'independent_audit'
DATA=Path('D:/AI+钢铁/research/overnight_20260930/data')
NIGHT=Path('D:/AI+钢铁/research/overnight_20261001')

def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.partial')
    tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8');os.replace(tmp,p)
def require(v,reason):
    if not v:raise AssertionError(reason)
def fingerprint(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()
def module(name,p):
    spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def main():
    # Actual identity/source is the first audit record, before imports or reads.
    import psutil
    process=psutil.Process(os.getpid());AUDIT.mkdir(parents=True,exist_ok=True)
    require(not (AUDIT/'AUDIT_COMPLETED.json').exists(),'Do not repeat completed independent audit')
    save(AUDIT/'AUDIT_DRIVER.json',dict(pid=process.pid,created=process.create_time(),exe=process.exe(),cmdline=process.cmdline(),
        source=str(Path(__file__).resolve()),source_sha256=sha(__file__),started_epoch=time.time(),not_training=True))
    try:audit()
    except Exception:
        save(AUDIT/'AUDIT_FAILED.json',dict(source_sha256=sha(__file__),traceback=traceback.format_exc(),training_started=0));raise

def audit():
    import numpy as np,pandas as pd,torch
    torch.set_num_threads(1)
    # Block network; loading trusted recorded model files never needs it.
    import socket
    def denied(*a,**k):raise RuntimeError('Independent local audit has no network access')
    socket.socket.connect=denied;socket.create_connection=denied
    session=read(ROOT/'SESSION.json');snapshot=Path(session['snapshot']);state=read(ROOT/'STATE.json')
    complete=read(ROOT/'COMPLETED.json');require(complete==dict(teacher_jobs=156,inner_jobs=3,outer_jobs=3,local_only=True),'Finite completion count')
    require(state['stage']=='completed' and not state['active'] and not state['failed'],'Finite phase not fully complete')
    source_records=[]
    for name,h in session['sources'].items():
        require(sha(snapshot/name)==h,'Frozen source '+name);source_records.append(dict(name=name,sha256=h))
    require(sha(session['runtime_path'])==session['runtime_sha256'],'Canonical runtime source')
    require(sha(DATA/'dataset.npz')==session['dataset_sha256'],'Official dataset container')
    require(sha(DATA/'protocol.json')==session['protocol_sha256'],'Actual protocol')
    original=(snapshot/'warm_channel_coupling_original.py').read_text(encoding='utf-8')
    expected=original
    for before,after in [('p=model.predict(qx,qparent);tp=model.predict(x,parent)','p=model.predict(qx,qparent)'),
            ("                     'train_composition_oof_parent_mae':float(abs(tp[:,1]-y[:,1]).mean()),\n",''),
            ("'train_prediction':model.predict(x,parent)","'train_prediction':None")]:
        require(expected.count(before)==1,'Declared adapter transformation anchor');expected=expected.replace(before,after)
    require(expected==(snapshot/'warm_channel_coupling_adapter.py').read_text(encoding='utf-8'),'Only declared three diagnostic deletions')
    recipe=session['scientific_recipe'];require(len(recipe['members'])==19 and len(set((r['tag'],r['seed']) for r in recipe['members']))==19,'19 actual unique members')
    require(len(recipe['roles']['base6'])==7 and len(recipe['roles']['top16'])==16,'Actual role allocation')
    require(recipe['members'][6]['seed']==260975 and 6 in recipe['roles']['base6'] and 6 in recipe['roles']['top16'],'Actual warm role')
    coefficient=.5*.3/7+.5/16
    bank=np.load(DATA/'dataset.npz',allow_pickle=False);X=bank['X'];ids=bank['ids'];names=bank['names'].tolist()
    # Do not read bank['y'] or metric-only query truth until all blind gates below.
    dist=module('_independent_c063_distribution',snapshot/'distribution.py')
    headmod=module('_independent_c063_head',snapshot/'warm_channel_coupling_adapter.py')
    runtime=module('_independent_actual_canonical_runtime',Path(session['runtime_path']))
    teachers={};teacher_records=[];identities=set();contexts={}

    def npz(p):
        with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
    def dataset_features(z):
        require(np.array_equal(z['fit_ids'],ids[z['fit_idx']]),'Actual FIT global ID order')
        require(np.array_equal(z['fit_x'],X[z['fit_idx']]),'Actual FIT feature rows')
        qidx=z.get('query_idx')
        if qidx is None:
            mapping={str(v):i for i,v in enumerate(ids)};qidx=np.asarray([mapping[str(v)] for v in z['query_ids']])
        require(np.array_equal(z['query_ids'],ids[qidx]) and np.array_equal(z['query_x'],X[qidx]),'Actual query feature/ID rows')
        require(not (set(z['fit_ids'].tolist())&set(z['query_ids'].tolist())),'FIT/query disjoint')
        require(z['names'].tolist()==names,'Actual feature schema')
    def inference(c,x):
        p=dist.validate_recipe(c['recipe']);cols=[names.index(n) for n in p['input_features']]
        net=dist._model(len(cols),np.ones((2,2)),c['cols'],p,c['seed']);net.load_state_dict(c['state_dict']);net.eval()
        arr=(x[:,cols]-np.asarray(c['center']))/np.asarray(c['scale'])
        with torch.no_grad():output=np.concatenate([net(torch.tensor(arr[i:i+p['batch_size']],dtype=torch.float32)).numpy() for i in range(0,len(arr),p['batch_size'])])
        return output[:,0,1] if output.ndim==3 else output[:,0]
    def member_gate(meta,weights,member_job,fit_idx):
        require(meta['job']==member_job and meta['source_sha256']==session['sources']['distribution.py'],'Member actual recipe/source')
        require(np.array_equal(meta['fit_idx'],fit_idx) and meta['evaluation_labels_used'] is False,'Member FIT-only actual roles')
        require(sha(weights)==meta['weights_sha256'],'Member saved tensor hash')
        expected_id=fingerprint(dict(job=member_job,fit_indices=list(map(int,fit_idx)),data=session['dataset_sha256'],source=session['warm_source_sha256']))
        require(meta['identity']==expected_id,'Exact member data/recipe identity')
        internal_train=set(meta['inner_train_global_idx']);internal_stop=set(meta['inner_stop_global_idx'])
        require(not internal_train&internal_stop and internal_train|internal_stop==set(map(int,fit_idx)),'FIT internal stop/train role coverage')
        c=torch.load(weights,map_location='cpu',weights_only=True)
        require(c['seed']==member_job['seed'] and c['recipe']==dist.validate_recipe(member_job['recipe']) and c['cols']==[1],'Checkpoint recipe/seed/active target')
        a=X[np.asarray(fit_idx)][:,[names.index(n) for n in c['recipe']['input_features']]]
        scale=a.std(0);scale=np.where(scale>1e-8,scale,1.)
        require(np.array_equal(np.asarray(c['center']),a.mean(0)) and np.array_equal(np.asarray(c['scale']),scale),'Frozen FIT normalization')
        require(all(torch.isfinite(v).all().item() for v in c['state_dict'].values()),'Finite saved tensors')
        return c

    for index,jp in enumerate(session['teacher_jobs']):
        job=read(jp);out=Path(job['out']);r=read(out/'RESULT.json');meta=read(r['metadata_path'])
        require(r['status']=='completed' and r['kind']=='teacher' and r['new_training'],'Actual one completed teacher fit')
        require(r['job_sha256']==sha(jp) and r['source_hashes']==session['sources'],'Teacher job/source hash')
        for stem in ['weights','metadata','prediction']:require(sha(r[stem+'_path'])==r[stem+'_sha256'],'Teacher '+stem+' hash')
        require(sha(job['context'])==job['context_sha256'],'Teacher context hash')
        if job['context'] not in contexts:contexts[job['context']]=npz(job['context'])
        z=contexts[job['context']];require(not any(k in z for k in ['query_y','selection_y','outer_y']),'Teacher query truth physically absent');dataset_features(z)
        require(job['member_job']==recipe['jobs'][job['member_job']['id']],'Fixed historical member recipe')
        c=member_gate(meta,r['weights_path'],job['member_job'],z['fit_idx']);require(meta['identity']==job['member_identity']==r['member_identity'],'Teacher identity binding')
        require(meta['identity'] not in identities,'Duplicate independent member job');identities.add(meta['identity'])
        saved=npz(r['prediction_path']);fresh=inference(c,z['query_x'])
        require(np.array_equal(saved['query_ids'],z['query_ids']) and np.array_equal(fresh,saved['prediction']),'156 teacher saved inference exact')
        require(np.isfinite(fresh).all() and (fresh>0).all(),'Teacher point validity')
        teachers[job['id']]=dict(job=job,result=r,meta=meta,prediction=fresh)
        teacher_records.append(dict(job=job['id'],identity=meta['identity'],RESULT_sha256=sha(out/'RESULT.json'),
            weights_sha256=r['weights_sha256'],metadata_sha256=r['metadata_sha256'],prediction_sha256=r['prediction_sha256'],
            fit_rows=len(z['fit_ids']),query_rows=len(z['query_ids']),epochs=meta['epochs'],saved_inference_exact=True))
        if index%26==25:save(AUDIT/'PROGRESS.json',dict(teacher_artifacts_and_forward_checked=index+1,phase='all_blind_and_role_gates_before_metric'))
    require(len(teachers)==156,'All156 actual teachers')

    canonical_records=[]
    def canonical(detail,fit_idx,query_idx):
        fitdir=DATA/'canonical_fits'/detail['identity'][:24];cm=read(fitdir/'FIT.json')
        require(cm['identity']==detail['identity'] and cm['fit_labels_only'] and not cm['query_target_fields'] and not cm['fitted_full_data_model_loaded'],'Actual fold-local canonical role declaration')
        require(cm['train_rows']==len(fit_idx) and cm['eval_rows']==len(query_idx),'Canonical actual row counts')
        require(sha(fitdir/'prediction.npy')==cm['prediction_sha256']==detail['prediction_sha256'],'Canonical prediction hash')
        manifest_path=fitdir/'models/ARTIFACT_MANIFEST.json';require(sha(manifest_path)==cm['models_manifest_sha256']==detail['models_manifest_sha256'],'Canonical model manifest hash')
        manifest=read(manifest_path)
        for section in ['models','sources']:
            # Runtime seal_models/verify_models binds model files to the fold
            # model directory and source/* to its canonical runtime ROOT.
            artifact_root=fitdir/'models' if section=='models' else Path(session['runtime_path']).parent
            for name,h in manifest[section].items():require(sha(artifact_root/name)==h,'Canonical model/source artifact '+name)
        frame=pd.DataFrame(X[query_idx],columns=names);frame.insert(0,'sample_id',ids[query_idx])
        p,parts=runtime.predict_frame(frame,models=fitdir/'models',return_parts=True);cached=np.load(fitdir/'prediction.npy',allow_pickle=False)
        require(np.array_equal(p,cached),'Actual canonical full restored formula exact')
        require(not(set(map(int,fit_idx))&set(map(int,query_idx))),'Canonical FIT/query disjoint')
        canonical_records.append(dict(identity=detail['identity'],fit_rows=len(fit_idx),query_rows=len(query_idx),
            prediction_sha256=cm['prediction_sha256'],manifest_sha256=cm['models_manifest_sha256'],saved_full_formula_exact=True))
        return p,parts
    def raw_formula(parts,members):
        a=np.asarray(members,float)
        return .5*(.7*parts['actual_baseline_time']+.3*a[recipe['roles']['base6']].mean(0))+.5*a[recipe['roles']['top16']].mean(0)
    def role_coverage(main_fit,calibration):
        coverage={int(v):0 for v in main_fit}
        for fit,query in calibration:
            require(set(map(int,fit))|set(map(int,query))==set(coverage) and not set(map(int,fit))&set(map(int,query)),'Calibration FIT role partition')
            for v in query:coverage[int(v)]+=1
        require(set(coverage.values())=={1},'Calibration own-FIT once-only row coverage')
    assembled_records=[];outer_parent_records=[];head_inputs={}
    for fold,plan in session['plans'].items():
        parentpath=next((DATA/'parents/canonical_fixed_T2_seven_network_v1'/fold).glob('*/metadata.json'));pm=read(parentpath)
        traces={r['stage']:r for r in pm['fit_trace']};raws=[]
        for raw in plan['raw_plans']:
            require(sha(raw['context'])==raw['context_sha256'],'Raw inner context hash');z=contexts[raw['context']];trace=traces[raw['role']]
            require(np.array_equal(z['fit_idx'],trace['fit_idx']) and np.array_equal(z['query_idx'],trace['eval_idx']),'Actual historical canonical inner role order')
            p,parts=canonical(trace['detail'],z['fit_idx'],z['query_idx'])
            require(np.array_equal(p,z['canonical_prediction']) and np.array_equal(parts['expert_times'],z['canonical_expert_times']) and np.array_equal(parts['actual_baseline_time'],z['canonical_actual_baseline_time']),'Canonical context caches exact')
            members=[]
            for member in recipe['members']:
                if 'rebuilt_job' in member:members.append(teachers[raw['members'][member['rebuilt_job']]]['prediction'])
                else:members.append(parts['expert_times'][[260927,260928,260931,260932,260933,260934].index(member['seed'])])
            raws.append((z,raw_formula(parts,members)))
        main=raws[0][0];role_coverage(main['fit_idx'],[(r[0]['fit_idx'],r[0]['query_idx']) for r in raws[1:]])
        shift=float(np.mean(np.concatenate([r[1]-r[0]['canonical_prediction'][:,1] for r in raws[1:]])))
        parent=np.column_stack([main['canonical_prediction'][:,0],raws[0][1]-shift]);assembled=read(ROOT/'assembled'/(fold+'_INNER_PARENT.json'))
        require(shift==assembled['calibration_shift'] and assembled['calibration_truth_used'] is False,'Inner FIT-only prediction-difference calibration')
        innerjob=read(ROOT/'jobs'/(fold+'_C063_seed261001_inner.json'));iz=npz(innerjob['context'])
        require(sha(innerjob['context'])==innerjob['context_sha256']==assembled['parent_context_sha256'] and np.array_equal(iz['query_parent'],parent),'Assembled19 member inner parent exact')
        dataset_features(iz);original_inner=npz(plan['inner_data']);require(sha(plan['inner_data'])==plan['inner_data_sha256'],'Actual matching inner source')
        require(np.array_equal(iz['selection_y'],original_inner['selection_y']) and np.array_equal(iz['query_ids'],original_inner['query_ids']),'Same local inner metric labels/IDs')
        outerjob=read(ROOT/'jobs'/(fold+'_C063_seed261001_outer.json'));oz=npz(outerjob['context']);dataset_features(oz)
        require(sha(outerjob['context'])==plan['outer_context_sha256']==outerjob['context_sha256'] and not any(k in oz for k in ['selection_y','query_y','outer_y']),'Outer physically blind capsule')
        require(set(iz['fit_ids'].tolist())|set(iz['query_ids'].tolist())==set(oz['fit_ids'].tolist()),'Current nested inner equals actual outer FIT')
        require(not(set(oz['query_ids'].tolist())&(set(iz['fit_ids'].tolist())|set(iz['query_ids'].tolist()))),'Outer query absent from all inner role worlds')
        done=read(plan['outer_W07_origin']['done_path']);require(done['status']=='completed' and done['official_scores_used_for_fitting'] is False,'Actual W07 parent completion')
        require(sha(done['prediction_path'])==done['prediction_sha256']==plan['outer_W07_origin']['prediction_sha256'] and sha(done['metadata_path'])==done['metadata_sha256'],'Historical W07 prediction/metadata hashes')
        wp=npz(done['prediction_path']);wm=read(done['metadata_path']);require(np.array_equal(wp['train_idx'],oz['fit_idx']) and np.array_equal(wp['valid_pred'],oz['query_parent']) and np.array_equal(ids[wp['valid_idx']],oz['query_ids']),'Actual W07 same-fold saved parent')
        require(np.array_equal(wm['calibration_fit_idx'],oz['fit_idx']) and wm['full_data_calibration_used'] is False,'Outer FIT-only calibration metadata')
        outer_raw=[]
        for fit_idx,query_idx,detail in [(np.asarray(t['fit_idx']),np.asarray(t['eval_idx']),t['detail']) for t in wm['calibration_trace']]+[(oz['fit_idx'],wp['valid_idx'],wm['outer_fit'])]:
            cp,parts=canonical(detail['canonical_fit'],fit_idx,query_idx);saved_members={m['job']['id']:m for m in detail['members']};members=[]
            for member in recipe['members']:
                if 'rebuilt_job' in member:
                    meta=saved_members[member['rebuilt_job']];weight=NIGHT/'cache/w07_members'/meta['identity'][:24]/'weights.pt'
                    c=member_gate(meta,weight,recipe['jobs'][member['rebuilt_job']],fit_idx);members.append(inference(c,X[query_idx]))
                else:members.append(parts['expert_times'][[260927,260928,260931,260932,260933,260934].index(member['seed'])])
            outer_raw.append((fit_idx,query_idx,cp,raw_formula(parts,members)))
        role_coverage(oz['fit_idx'],[(r[0],r[1]) for r in outer_raw[:-1]])
        osh=float(np.mean(np.concatenate([r[3]-r[2][:,1] for r in outer_raw[:-1]])))
        reconstructed=np.column_stack([outer_raw[-1][2][:,0],outer_raw[-1][3]-osh])
        require(osh==wm['calibration_shift_minutes']==done['calibration_shift_minutes'] and np.array_equal(reconstructed,oz['query_parent']),'Outer full19 formula and FIT-only calibration exact')
        require(sha(plan['outer_T2_prediction_path'])==plan['outer_T2_prediction_sha256'] and np.array_equal(np.load(plan['outer_T2_prediction_path'],allow_pickle=False),outer_raw[-1][2]),'Actual same-FIT T2 control full formula')
        head_inputs[fold]=dict(inner=(innerjob,iz),outer=(outerjob,oz))
        assembled_records.append(dict(fold=fold,calibration_shift=shift,parent_exact=True,FIT_calibration_coverage_once=True,truth_used_for_calibration=False))
        outer_parent_records.append(dict(fold=fold,calibration_shift=osh,parent_exact=True,FIT_calibration_coverage_once=True,full19_forward_recomputed=True))
        save(AUDIT/'PROGRESS.json',dict(teacher_artifacts_and_forward_checked=156,canonical_full_formula_checked=len(canonical_records),parent_fold=fold,phase='before_metric'))

    heads=[];restored_models=[];chronology=[]
    for fold,plan in session['plans'].items():
        inner_result=None
        for stage in ['inner','outer']:
            job,z=head_inputs[fold][stage];out=Path(job['out']);r=read(out/'RESULT.json')
            require(r['status']=='completed' and r['kind']=='head' and r['seed']==261001 and r['stage']==stage and r['source_hashes']==session['sources'],'Actual C063 head recipe/source')
            require(r['job_sha256']==sha(ROOT/'jobs'/(job['id']+'.json')),'Head launch packet hash')
            for stem in ['model','prediction','curves']:require(sha(r[stem+'_path'])==r[stem+'_sha256'],'Head '+stem+' hash')
            for key in ['warm_checkpoint','warm_metadata']:require(sha(job[key])==job[key+'_sha256'],'OwnFIT warm binding '+key)
            warm=read(job['warm_metadata']);require(np.array_equal(warm['fit_idx'],z['fit_idx']) and warm['job']==recipe['jobs']['pool_base_260975'] and warm['evaluation_labels_used'] is False,'Head same-FIT member6 seed260975')
            warm_tensor=member_gate(warm,job['warm_checkpoint'],recipe['jobs']['pool_base_260975'],z['fit_idx'])
            require(warm_tensor['seed']==260975,'Actual six warm checkpoint seeds, not recorded constants')
            saved=npz(r['prediction_path']);require(np.array_equal(saved['query_ids'],z['query_ids']) and np.array_equal(saved['parent'],z['query_parent']),'Head actual IDs/parent')
            model=headmod.WarmChannelCoupling.load(r['model_path']);fresh=model.predict(z['query_x'],z['query_parent'])
            require(np.array_equal(fresh,saved['prediction']) and np.array_equal(fresh[:,0],z['query_parent'][:,0]),'Six nonzero saved head forward and Iron exact')
            require(model.config['member_coefficient']==coefficient and model.config['coupling']=='bilinear' and model.config['readout']=='direct' and model.seed==261001,'Head membership coefficient/architecture')
            require(model.epochs==r['selected_settings']['epochs']==r['selected_iterations'],'Actual selected epoch')
            require(all(not p.requires_grad for p in model.original.parameters()),'Original expert frozen')
            curves=read(r['curves_path']);require(all(np.isfinite(row['training_expert_physical_mae']) and row['training_expert_physical_mae']>=0 and row['original_expert_parameters_frozen'] for row in curves),'All6 FIT curves valid')
            expected_epoch=120 if stage=='inner' else model.epochs;expected_points=list(range(10,expected_epoch+1,10))
            if expected_epoch and expected_epoch%10:expected_points.append(expected_epoch)
            require([row['epoch'] for row in curves]==expected_points,'Actual complete curve checkpoint sequence')
            if stage=='inner':
                best=float(np.abs(z['query_parent'][:,1]-z['selection_y'][:,1]).mean());picked=0
                for row in curves:
                    value=row['internal_selection_composition_time_mae']
                    if value<best:best=value;picked=row['epoch']
                require(picked==model.epochs and float(np.abs(fresh[:,1]-z['selection_y'][:,1]).mean())==best,'Own-inner completed-point epoch selected only')
                inner_result=r
            else:
                frozen=read(job['frozen_selection_path']);require(sha(job['frozen_selection_path'])==job['frozen_selection_sha256'],'Outer fixed selection hash')
                require(frozen['selected_settings']==r['selected_settings']==inner_result['selected_settings'] and frozen['inner_RESULT_sha256']==sha(Path(head_inputs[fold]['inner'][0]['out'])/'RESULT.json'),'Inner freeze reused exactly by outer')
                require(frozen['source_hashes']==session['sources'] and frozen['inner_selection_finished'] and frozen['outer_truth_read'] is False,'Actual freeze source/role declaration')
                require(not any('selection' in key for row in curves for key in row),'No outer target metric in training curves')
                chronology.append(dict(fold=fold,inner_result_epoch=Path(head_inputs[fold]['inner'][0]['out'],'RESULT.json').stat().st_mtime,
                    freeze_epoch=Path(job['frozen_selection_path']).stat().st_mtime,outer_worker_epoch=(out/'WORKER.json').stat().st_mtime,
                    outer_result_epoch=(out/'RESULT.json').stat().st_mtime))
            restored_models.append((fold,stage,model,z,r,saved))
            heads.append(dict(job=job['id'],stage=stage,fold=fold,epochs=model.epochs,model_sha256=r['model_sha256'],
                prediction_sha256=r['prediction_sha256'],curves_sha256=r['curves_sha256'],curve_points=len(curves),
                saved_inference_exact=True,Iron_exact=True,coupling_parameter_l2=float(torch.cat([p.detach().flatten() for p in model.coupling.parameters()]).norm()),
                training_curves=curves))
    gate=read(ROOT/'PRE_METRIC_GATE.json');require(gate['passed'] and gate['source_hashes']==session['sources'],'Original all-blind source gate')
    gate_epoch=(ROOT/'PRE_METRIC_GATE.json').stat().st_mtime;report_epoch=(ROOT/'REPORT.json').stat().st_mtime
    for c in chronology:require(c['inner_result_epoch']<=c['freeze_epoch']<=c['outer_worker_epoch']<=c['outer_result_epoch']<=gate_epoch<=report_epoch,'Observed freeze/artifact/gate/metric chronology')
    pre=dict(passed=True,source_sha256=sha(__file__),session_sha256=sha(ROOT/'SESSION.json'),frozen_sources=session['sources'],
        teacher_artifacts_checked=156,head_artifacts_checked=6,teacher_saved_inference_exact=156,head_saved_inference_exact=6,
        all_roles_and_calibration_coverage_exact=True,all_original_local_parent_formulas_exact=True,own_inner_freeze_then_outer_fit=True,
        independent_metric_truth_not_yet_read=True,original_gate_sha256=sha(ROOT/'PRE_METRIC_GATE.json'),chronology=chronology,
        first_truth_claim='Only scoring worker truth reads are gated; prepare pre-materialized metric targets from the full official bank before head freezing.')
    save(AUDIT/'PRE_METRIC_AUDIT_GATE.json',pre)
    # Independent metric read only after all sources/roles/inference/hash gates.
    yall=bank['y'];metric_records=[];original_report=read(ROOT/'REPORT.json')
    def metric(y,p):
        w=np.abs(y-p).sum(0)/np.abs(y).sum(0)
        return dict(wmape_iron=float(w[0]),wmape_time=float(w[1]),score=float(100-50*w.sum()))
    def metric_equal(a,b):require(a==b,'Independent dual metric exact')
    for fold,stage,model,z,r,saved in restored_models:
        require(np.array_equal(z['fit_y'],yall[z['fit_idx']]),'FIT target official bank exact')
        require(model.loss_scale==float(z['fit_y'][:,1].mean()) and model.lower==float(z['fit_y'][:,1].min()*.25) and model.upper==float(z['fit_y'][:,1].max()*4),'FIT-only target unit/bounds')
        if stage=='inner':
            met=metric(z['selection_y'],saved['prediction']);parent=metric(z['selection_y'],z['query_parent'])
            metric_equal(met,r['inner_metric']);metric_equal(parent,r['parent_inner_metric'])
            metric_records.append(dict(fold=fold,stage=stage,candidate=met,parent=parent,delta_vs_parent=met['score']-parent['score']))
        else:
            plan=session['plans'][fold];require(sha(plan['metric_truth_path'])==plan['metric_truth_sha256'],'Metric-only target source binding')
            truth=npz(plan['metric_truth_path']);require(np.array_equal(truth['query_ids'],z['query_ids']),'Outer metric actual ID order')
            mapping={str(v):i for i,v in enumerate(ids)};qidx=np.asarray([mapping[str(v)] for v in truth['query_ids']]);require(np.array_equal(truth['query_y'],yall[qidx]),'Actual outer official bank targets')
            met=metric(truth['query_y'],saved['prediction']);parent=metric(truth['query_y'],saved['parent']);t2=metric(truth['query_y'],np.load(plan['outer_T2_prediction_path'],allow_pickle=False))
            row=next(v for v in original_report['records'] if v['fold']==fold);metric_equal(met,row['candidate']);metric_equal(parent,row['actual_W07_parent']);metric_equal(t2,row['actual_T2'])
            require(met['score']-parent['score']==row['delta_vs_W07'] and met['score']-t2['score']==row['delta_vs_T2'],'Original parent deltas exact')
            metric_records.append(dict(fold=fold,stage=stage,candidate=met,parent=parent,T2=t2,delta_vs_W07=row['delta_vs_W07'],delta_vs_T2=row['delta_vs_T2']))
    for path,z in contexts.items():require(np.array_equal(z['fit_y'],yall[z['fit_idx']]),'Teacher official FIT labels exact')
    for name,h in session['sources'].items():require(sha(snapshot/name)==h,'Source remained unchanged during audit')
    scope=dict(minimal_equation_equivalent_same_target_C063=True,complete_858_nested_protocol=False,official_package_byteexact=False,
        no_training_repeated=True,training_started=0,all_156_teacher_trajectories_rebuilt=False,all_6_head_trajectories_rebuilt=False,
        saved_inference_scope='All156new teacher checkpoints,6head models,24canonical cached worlds, and156existing outer W07 member references; no optimization replay.',
        development_folds_reused=True,historical_recipe_selection_reused=True,new_seed_sweep=False,official_scores_for_fit_or_selection=False,
        original689_confirmation_not_used=True,prepare_truth_materialized_before_head_freeze=True,
        tiny_gate_limitation='Tiny qparent was true query labels, forcing selectedepoch0; tiny saved inference only checked identity. This independent audit checks six actual nonzero selected heads.')
    save(AUDIT/'AUDIT_REVIEW.json',dict(passed=True,sources=source_records,teacher_artifacts=teacher_records,heads=heads,
        canonical_formula_replays=canonical_records,inner_parent_formula=assembled_records,outer_parent_formula=outer_parent_records,
        dual_metric_records=metric_records,pre_metric_audit_gate_sha256=sha(AUDIT/'PRE_METRIC_AUDIT_GATE.json'),scope=scope))
    save(AUDIT/'AUDIT_COMPLETED.json',dict(passed=True,source_sha256=sha(__file__),review_sha256=sha(AUDIT/'AUDIT_REVIEW.json'),
        teacher_artifacts=156,head_artifacts=6,canonical_full_formula_replays=len(canonical_records),training_started=0,
        completed_epoch=time.time(),scope=scope))
    print(json.dumps(dict(passed=True,teacher_artifacts=156,head_artifacts=6,canonical_full_formula_replays=len(canonical_records),training_started=0),ensure_ascii=False))

if __name__=='__main__':main()
