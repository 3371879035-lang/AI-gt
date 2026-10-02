"""Private complete CPU export for an actual completed own-inner deep recipe.

prepare is provenance-only. train performs fixed official full FIT, infer computes
unlabelled test predictions; verify launches two fresh independent interpreters.
No query truth, external pretrained weights, GPU, or competition upload.
"""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import argparse,csv,hashlib,importlib.util,json,pickle,shutil,subprocess,sys,time,zipfile
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
ORIGINAL_ROOT=Path('D:/AI+钢铁/research/overnight_breakthrough_20261003/deep_transformer')
BUILD_ROOT=ORIGINAL_ROOT/'full_builds'
HELPER=Path('D:/AI+钢铁/research/bold_search_20261002/full_export_v7/export.py')
HELPER_SHA256='9f5143fc63a6f14a42ebd5e79ef563de0447c39f4ed6b52325200ee20bbd30de'
PYTHON=Path('D:/python/python.exe')
HEADER=['sample_id','pred_tap_iron','pred_tap_time_len']

def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.partial')
    tmp.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8');os.replace(tmp,p)
def require(ok,reason):
    if not ok:raise ValueError(reason)
def npz(p):
    with np.load(p,allow_pickle=False) as d:return {k:d[k].copy() for k in d.files}
def module(path,name):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
def safe_build(build):
    b=Path(build).resolve();require(b.is_relative_to(BUILD_ROOT.resolve()) and b!=BUILD_ROOT.resolve(),'Build must be a new private full_builds descendant');return b
def tree_hashes(path):return {p.relative_to(path).as_posix():sha(p) for p in sorted(Path(path).rglob('*')) if p.is_file() and '__pycache__' not in p.parts}
def offline():
    import socket
    def block(*a,**k):raise RuntimeError('Network forbidden during full FIT/inference')
    socket.socket.connect=block;socket.create_connection=block;socket.getaddrinfo=block
def recipe_from_actual(result_path):
    verifier=module(ORIGINAL_ROOT/'verification.py','deep_verification_recipe')
    session=read(ORIGINAL_ROOT/'SESSION.json');verifier.source_gate(session)
    r=verifier.chosen_result(result_path,session)
    require(r['steps']>0,'Zero-step inherited parent is a control, not a new submission candidate')
    require(r['completed_steps']>=8192,'Complete cold observation grace before declaring a full candidate')
    require(r['config'] in session['grammar'],'Recipe is not an actual frozen deep branch')
    return dict(candidate=r['config']['id']+'_'+r['fold']+'_step'+str(r['steps']),config=r['config'],
        fixed_steps=r['steps'],seed=session['seed'],origin=r['config']['origin'],
        source_result=str(Path(result_path).resolve()),source_result_sha256=sha(result_path),
        source_job_packet=r['job_packet'],source_job_packet_sha256=r['job_packet_sha256'],
        source_job=r['id'],own_inner_fold=r['fold'],completed_observation_steps=r['completed_steps'],
        sources=session['sources'],snapshot=session['snapshot'],worker_session_sha256=sha(ORIGINAL_ROOT/'SESSION.json'),
        model_entry='deep_model.py',selection_supplied=False,outer_test_or_official_tuning=False,
        source_of_budget='actual completed own-inner selected point',official_score=None)
def direct_inputs(helper):
    """Raw22 cold direct has no dependency on T2 teacher data/model weights."""
    train_path=helper.BASE/'data/official_train.npz';test_path=helper.BASE/'data/official_test_features.npz'
    require(sha(train_path)==helper.TRAIN_HASH and sha(test_path)==helper.TEST_HASH,'Official raw source hash')
    train,test=npz(train_path),npz(test_path)
    require(set(train)=={'X','y','ids','names'} and set(test)=={'X','ids','names'},'Official train/unlabelled test schema')
    require(train['X'].shape==(2754,22) and train['y'].shape==(2754,2) and test['X'].shape==(322,22),'Official actual dimensions')
    require(np.isfinite(train['X']).all() and np.isfinite(test['X']).all() and np.isfinite(train['y']).all() and (train['y']>0).all(),'Official finite values')
    require(train['names'].tolist()==helper.FEATURES and test['names'].tolist()==helper.FEATURES,'Canonical field order')
    require(len(set(train['ids']))==2754 and len(set(test['ids']))==322 and not(set(train['ids'])&set(test['ids'])),'Actual official ID roles')
    source_session=read(helper.BASE/'SESSION.json')
    require(source_session['train_sha256']==helper.TRAIN_HASH and source_session['test_feature_sha256']==helper.TEST_HASH,'Official export source manifest')
    audit=dict(train_sha256=helper.TRAIN_HASH,test_feature_sha256=helper.TEST_HASH,
        source_session_sha256=sha(helper.BASE/'SESSION.json'),official_source_hashes=source_session['official_source_hashes'],
        train_rows=2754,test_rows=322,fields=helper.FEATURES,test_targets_physically_absent=True,
        teacher_data_or_model_opened=False,parent_used=False,original_confirmation_used=False)
    return train,test,audit
def prepare(build,result_path):
    b=safe_build(build);require(not b.exists(),'Refuse overwrite of prepared/trained candidate')
    recipe=recipe_from_actual(result_path)
    require(sha(HELPER)==HELPER_SHA256,'Audited input/helper source changed')
    helper=module(HELPER,'audited_full_input_helper')
    # Reads official FIT and unlabelled test features; audited teacher roles/hash.
    if recipe['origin']=='direct':train,test,audit=direct_inputs(helper)
    else:train,test,oof,parent,runtime,models,audit=helper.audit_inputs()
    b.mkdir(parents=True);shutil.copy2(__file__,b/'full_export.py');shutil.copy2(HELPER,b/'helpers_export.py')
    (b/'head_source').mkdir()
    for name,digest in recipe['sources'].items():
        source=Path(recipe['snapshot'])/name;require(sha(source)==digest,'Frozen head source '+name);shutil.copy2(source,b/'head_source'/name)
    np.savez_compressed(b/'fit.npz',X=train['X'],y=train['y'],ids=train['ids'],names=train['names'],
                        **({'oof_parent':oof} if recipe['origin']=='time' else {}))
    np.savez_compressed(b/'test_features.npz',X=test['X'],ids=test['ids'],names=test['names'])
    if recipe['origin']=='time':
        shutil.copytree(runtime,b/'parent_runtime',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
        shutil.copytree(models,b/'parent_models',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
        np.savez_compressed(b/'parent_reference.npz',prediction=parent,query_ids=test['ids'])
    recipe.update(exporter_sha256=sha(b/'full_export.py'),helper_sha256=sha(b/'helpers_export.py'))
    write(b/'recipe.json',recipe)
    provenance=dict(input_audit=audit,scope='Only a new cold contextual Transformer is freshly full-FIT trained',
        parent_training_scope='Time origin uses audited historical frozen parents, not newly retrained by this exporter',
        parent_used=recipe['origin']=='time',train_rows=2754,test_rows=322,test_targets_physically_absent=True,
        oof_teacher_FIT_size=1836 if recipe['origin']=='time' else None,
        query_teacher_FIT_size=2754 if recipe['origin']=='time' else None,
        OOF_to_full_teacher_scale_difference=recipe['origin']=='time',
        FIT_memory_for_inference_is_private_model_dependency=True,
        raw22_direct_parent_slots='NaN and physically ignored' if recipe['origin']=='direct' else None,
        development_folds_reused=True,original_confirmation_used=False,
        full_FIT_not_yet_performed=True,candidate_not_yet_ready=True)
    write(b/'PROVENANCE.json',provenance)
    protected=['full_export.py','helpers_export.py','recipe.json','PROVENANCE.json','fit.npz','test_features.npz']
    if recipe['origin']=='time':protected.append('parent_reference.npz')
    locks={name:sha(b/name) for name in protected}
    for folder in ('head_source','parent_runtime','parent_models'):
        if (b/folder).exists():locks.update({folder+'/'+name:digest for name,digest in tree_hashes(b/folder).items()})
    write(b/'LOCKS.json',locks);write(b/'BUILD_STATUS.json',dict(state='PREPARED_NOT_TRAINED',full_fit_performed=False,ready_submission=False,locks_sha256=sha(b/'LOCKS.json')))
    return dict(state='PREPARED_NOT_TRAINED',build=str(b),candidate=recipe['candidate'])
def check(build):
    b=safe_build(build);locks=read(b/'LOCKS.json');status=read(b/'BUILD_STATUS.json')
    require(status['locks_sha256']==sha(b/'LOCKS.json'),'Lock manifest changed')
    for name,digest in locks.items():require(sha(b/name)==digest,'Locked artifact changed '+name)
    recipe=read(b/'recipe.json');require(recipe['exporter_sha256']==sha(b/'full_export.py'),'Exporter source')
    require(sha(__file__)==recipe['exporter_sha256'],'Executing exporter source differs from frozen build')
    require(recipe['helper_sha256']==sha(b/'helpers_export.py'),'Helper source')
    return b,recipe,status
def head_module(b):
    sys.path.insert(0,str(b/'head_source'))
    # A clean process contains no other task's model/common modules.
    for name in ('deep_model','column_runtime','common'):
        if name in sys.modules:
            require(Path(sys.modules[name].__file__).resolve().is_relative_to((b/'head_source').resolve()),'Model module came from other runtime')
    import deep_model
    return deep_model
def head_x(raw,origin,parent=None):
    require(raw.ndim==2 and raw.shape[1]==22 and np.isfinite(raw).all(),'Official raw22')
    if origin=='direct':return np.column_stack([raw,np.full((len(raw),2),np.nan)])
    require(parent is not None and parent.shape==(len(raw),2) and np.isfinite(parent).all() and (parent>0).all(),'Legal actual parent')
    return np.column_stack([raw,parent])
def train(build):
    b,recipe,status=check(build);require(status['state']=='PREPARED_NOT_TRAINED','Single-shot full FIT; do not overwrite')
    offline();d=npz(b/'fit.npz');q=npz(b/'test_features.npz')
    expected={'X','y','ids','names'}|({'oof_parent'} if recipe['origin']=='time' else set())
    require(set(d)==expected and set(q)=={'X','ids','names'},'Physical full FIT/unlabelled schema')
    require(d['X'].shape==(2754,22) and q['X'].shape==(322,22) and not(set(d['ids'])&set(q['ids'])),'Actual full FIT/query roles')
    m=head_module(b).create(recipe['config']);m.bind_ids(d['ids'],q['ids']);x=head_x(d['X'],recipe['origin'],d.get('oof_parent'));started=time.monotonic()
    import psutil
    process=psutil.Process(os.getpid())
    write(b/'TRAINING_DRIVER.json',dict(pid=process.pid,created=process.create_time(),exe=process.exe(),cmdline=process.cmdline(),source_sha256=sha(b/'full_export.py'),started_epoch=time.time()))
    # Fixed mode must not touch any selection labels or query features.
    history=m.fit(x,d['y'],fixed=recipe['fixed_steps'],selection=None,seed=recipe['seed'])
    require(m.steps==recipe['fixed_steps'] and history['completed_steps']==recipe['fixed_steps'],'Frozen full FIT step honored')
    model_path=b/'model.pkl';model_path.write_bytes(pickle.dumps(m,protocol=5));loaded=pickle.loads(model_path.read_bytes())
    # Save/load check on only a small FIT feature subset, no query labels.
    probe=x[:8];p=m.predict(probe);require(np.array_equal(p,loaded.predict(probe)),'Full model save/load')
    if recipe['origin']=='direct':
        alt=probe.copy();alt[:,22:]=123456.0;require(np.array_equal(p,m.predict(alt)),'Direct must ignore parent slots')
    write(b/'CURVES.json',history['curves']);write(b/'STAGES.json',history['stage_events'])
    receipt=dict(state='FULL_FIXED_FIT_COMPLETED',fit_rows=2754,query_rows_not_used=322,
        fixed_steps=recipe['fixed_steps'],actual_steps=m.completed_steps,selected_step_fixed=True,selection_supplied=False,
        model_sha256=sha(model_path),recipe_sha256=sha(b/'recipe.json'),locks_sha256=sha(b/'LOCKS.json'),
        source_hashes=recipe['sources'],curves_sha256=sha(b/'CURVES.json'),stages_sha256=sha(b/'STAGES.json'),
        save_load_exact=True,network_blocked=True,CPU_only=True,resource_threads=1,
        parent_slot_dependency=recipe['origin']=='time',elapsed_seconds=time.monotonic()-started,
        new_full_FIT_scope='new contextual model only; Time frozen parent was audited historical full model')
    write(b/'TRAINING_RECEIPT.json',receipt);status.update(state='TRAINED_NOT_VERIFIED',full_fit_performed=True)
    write(b/'BUILD_STATUS.json',status);return receipt
def fresh_parent(b,test):
    helper=module(b/'helpers_export.py','frozen_export_helpers');runtime=helper.load_module(b/'parent_runtime/runtime.py','canonical_runtime')
    runtime.verify_models(b/'parent_models');import pandas as pd
    frame=pd.DataFrame(test['X'],columns=test['names']);frame['sample_id']=test['ids']
    parent=np.asarray(runtime.predict_frame(frame,models=b/'parent_models'))
    ref=npz(b/'parent_reference.npz');require(np.array_equal(ref['query_ids'],test['ids']),'Parent IDs')
    require(np.allclose(parent,ref['prediction'],atol=1e-8,rtol=0),'Actual frozen parent replay drift')
    return parent,float(np.max(np.abs(parent-ref['prediction'])))
def write_submission(folder,ids,prediction):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    require(len(set(ids.tolist()))==len(ids) and prediction.shape==(len(ids),2) and np.isfinite(prediction).all() and (prediction>0).all(),'Submission rows/values')
    csv_path=folder/'result.csv'
    with csv_path.open('w',encoding='utf-8',newline='') as stream:
        w=csv.writer(stream,lineterminator='\n');w.writerow(HEADER)
        for name,row in zip(ids,prediction):w.writerow([name,f'{row[0]:.10f}',f'{row[1]:.10f}'])
    zip_path=folder/'求放过_bf_tap_predict_round2.zip'
    with zipfile.ZipFile(zip_path,'w',compression=zipfile.ZIP_DEFLATED) as z:
        info=zipfile.ZipInfo('result.csv',date_time=(2026,10,3,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED;z.writestr(info,csv_path.read_bytes())
    return csv_path,zip_path
def validate_submission(folder,ids):
    folder=Path(folder)
    with (folder/'result.csv').open(encoding='utf-8',newline='') as stream:
        rows=list(csv.reader(stream));require(rows[0]==HEADER and [r[0] for r in rows[1:]]==ids.tolist(),'CSV columns/IDs/order')
        p=np.asarray([r[1:] for r in rows[1:]],float);require(p.shape==(len(ids),2) and np.isfinite(p).all() and (p>0).all(),'CSV numeric shape')
    with zipfile.ZipFile(folder/'求放过_bf_tap_predict_round2.zip') as z:require(z.namelist()==['result.csv'] and z.read('result.csv')==(folder/'result.csv').read_bytes(),'ZIP only result.csv')
def infer(build,destination):
    b,r,status=check(build);require(status['full_fit_performed'],'Actual full FIT first');offline()
    training=read(b/'TRAINING_RECEIPT.json');require(training['model_sha256']==sha(b/'model.pkl'),'Fitted model identity')
    require(training['recipe_sha256']==sha(b/'recipe.json') and training['locks_sha256']==sha(b/'LOCKS.json'),'Fit source/data bindings')
    require(training['curves_sha256']==sha(b/'CURVES.json') and training['stages_sha256']==sha(b/'STAGES.json'),'Actual full trajectory identity')
    d=npz(b/'test_features.npz');require(set(d)=={'X','ids','names'} and d['X'].shape==(322,22),'Label-blind test only')
    parent,drift=fresh_parent(b,d) if r['origin']=='time' else (None,None)
    head_module(b);m=pickle.loads((b/'model.pkl').read_bytes());x=head_x(d['X'],r['origin'],parent);p=m.predict(x)
    require(np.array_equal(p,m.predict(x)),'Repeated inference exact')
    if r['origin']=='time':require(np.array_equal(p[:,0],parent[:,0]),'Old Iron exact')
    folder=(b/destination).resolve();require(folder.is_relative_to(b) and folder!=b,'Inference output descendant')
    csv_path,zip_path=write_submission(folder,d['ids'],p);validate_submission(folder,d['ids'])
    receipt=dict(state='FRESH_INFERENCE_COMPLETED',process_id=os.getpid(),executable=sys.executable,candidate=r['candidate'],
        result_sha256=sha(csv_path),zip_sha256=sha(zip_path),rows=322,test_targets_physically_absent=True,
        actual_frozen_parent_model_executed=r['origin']=='time',fresh_parent_max_absolute_drift=drift,
        full_fit_receipt_sha256=sha(b/'TRAINING_RECEIPT.json'),model_sha256=sha(b/'model.pkl'),network_blocked=True,
        source_job=r['source_job'],fixed_steps=r['fixed_steps'],official_score=None)
    write(folder/'INFERENCE_RECEIPT.json',receipt);return receipt
def verify(build):
    b,r,status=check(build);require(status['full_fit_performed'],'Actual full FIT first')
    receipts=[]
    for name in ('fresh_1','fresh_2'):
        require(not (b/name).exists(),'Do not silently overwrite fresh-process evidence')
        run=subprocess.run([str(PYTHON),'-X','utf8','-B',str(b/'full_export.py'),'infer','--build',str(b),'--destination',name],
            capture_output=True,text=True,encoding='utf-8',timeout=1800)
        write(b/(name+'_PROCESS_LOG.json'),dict(returncode=run.returncode,stdout=run.stdout[-5000:],stderr=run.stderr[-5000:]))
        require(run.returncode==0,'Fresh interpreter inference failed '+run.stderr[-3000:]);receipts.append(read(b/name/'INFERENCE_RECEIPT.json'))
    a,c=receipts;require(a['process_id']!=c['process_id'] and a['process_id']!=os.getpid(),'Independent interpreters')
    require(a['result_sha256']==c['result_sha256'] and a['zip_sha256']==c['zip_sha256'],'Two fresh CSV/ZIP bytes identical')
    if (b/'submission').exists():
        ids=npz(b/'test_features.npz')['ids'];validate_submission(b/'submission',ids)
        require(sha(b/'submission/result.csv')==a['result_sha256'] and sha(b/'submission/求放过_bf_tap_predict_round2.zip')==a['zip_sha256'],'Previously exported submission differs from two fresh processes')
    else:shutil.copytree(b/'fresh_1',b/'submission')
    ready=dict(state='READY_SUBMISSION',candidate=r['candidate'],fit_rows=2754,test_rows=322,source_job=r['source_job'],
        fixed_steps=r['fixed_steps'],full_fixed_fit_completed=True,two_fresh_processes=True,fresh_csv_exact=True,fresh_zip_exact=True,
        zip_path=str(b/'submission/求放过_bf_tap_predict_round2.zip'),zip_sha256=a['zip_sha256'],csv_sha256=a['result_sha256'],
        recipe_sha256=sha(b/'recipe.json'),training_receipt_sha256=sha(b/'TRAINING_RECEIPT.json'),
        official_score=None,local_only=True,improvement_not_proven_from_engineering_checks=True,private_data_models_predictions=True)
    write(b/'READY_SUBMISSION.json',ready);status.update(state='READY_SUBMISSION',ready_submission=True);write(b/'BUILD_STATUS.json',status);return ready
def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','train','infer','verify']);p.add_argument('--build',required=True)
    p.add_argument('--source-result');p.add_argument('--destination',default='submission');a=p.parse_args()
    if a.command=='prepare':result=prepare(a.build,a.source_result)
    elif a.command=='infer':result=infer(a.build,a.destination)
    else:result=globals()[a.command](a.build)
    print(json.dumps(result,ensure_ascii=False))
if __name__=='__main__':main()
