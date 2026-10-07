"""Existing frozen geometry/FIT/constant decoder audit; zero optimization."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
from datetime import datetime,timezone
import csv,hashlib,json,pickle,sys,time,traceback
import numpy as np
import torch
from threadpoolctl import threadpool_limits
OUT=Path(__file__).resolve().parent
LINE=OUT.parent
TASK=LINE.parent
GEOM=TASK/'rank_geometry_recovery_v1'
SNAP=GEOM/'snapshot'
sys.path.insert(0,str(SNAP))
from model import Preprocessor,state_hash,literal_kernel
from adapter import tree_hash,SCHEMA
TARGETS={'dev0':20480,'dev1':16384,'dev2':1280}
OFFICIAL=TASK.parent/'full_export_top5_20261001/data/official_train.npz'
SAMPLES=Path(r'D:\AI+钢铁\复赛_train\train_samples.csv')
EXPECTED_OFFICIAL_SHA='937bf381b83e99524138664308d75536d0ff7f62dd5513bb13c5e8f3ff0e42ab'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def require(x,m):
    if not x:raise ValueError(m)
def same(a,b):return np.array_equal(np.asarray(a),np.asarray(b),equal_nan=True)
def arraysha(a):
    a=np.asarray(a);return hashlib.sha256(str(a.dtype).encode()+repr(a.shape).encode()+np.ascontiguousarray(a).tobytes()).hexdigest()
def fit_targets_only(ids):
    """Convert only allowed FIT target rows; all other CSV label values ignored."""
    allowed={str(x) for x in ids};rows={}
    with SAMPLES.open('r',encoding='utf-8-sig',newline='') as h:
        for row in csv.DictReader(h):
            key=row['sample_id']
            if key not in allowed:continue
            require(key not in rows,'Unique actual official FIT sampleID')
            rows[key]=[float(row['tap_iron']),float(row['tap_time_len'])]
    require(set(rows)==allowed,'Every actual allowed FIT ID exists in official samples')
    return np.asarray([rows[str(x)] for x in ids],dtype=np.float64)
def run():
    started=time.monotonic();OUT.mkdir(exist_ok=True);session=read(GEOM/'SESSION.json');sources=session['sources'];rows=[];controls={}
    require(sha(OFFICIAL)==EXPECTED_OFFICIAL_SHA,'Audited official training archive identity')
    official=np.load(OFFICIAL,allow_pickle=False);official_x=official['X'];official_ids=official['ids'];names=official['names'].tolist()
    # The official archive y member is deliberately never requested.
    mapping={str(v):i for i,v in enumerate(official_ids)}
    require(official_x.shape==(2754,22) and len(mapping)==2754,'Actual official feature/ID archive')
    for n,h in sources.items():require(sha(SNAP/n)==h,'Frozen actual encoder source '+n)
    torch.set_num_threads(1)
    try:
        with threadpool_limits(1),torch.no_grad():
            for fold,step in TARGETS.items():
                sid='inner_G_rnc_absolute_time_'+fold+'__to'+str(step);out=GEOM/'results'/sid;jp=GEOM/'jobs'/(sid+'.json');r=read(out/'RESULT.json');job=read(jp)
                require(r['stage']=='inner' and r['fold']==fold and r['completed_steps']==step and r['config']['origin']=='absolute_time' and r['config']['risk']=='rnc','Pre-fixed actual geometry role/budget '+fold)
                require(r['sources']==job['sources']==sources and r['config']==job['config'] and r['data_sha256']==job['data_sha256'],'Selected exact source/config packet '+fold)
                artifact={}
                for name,key in [('model.pkl','model_sha256'),('checkpoint.pkl','checkpoint_sha256'),('prediction.npz','prediction_sha256'),('CURVES.json','curves_sha256'),('STAGES.json','stage_events_sha256')]:artifact[name]=sha(out/name);require(artifact[name]==r[key],'Selected actual artifact '+fold+' '+name)
                require(sha(job['data'])==job['data_sha256'],'Selected actual legal five-key packet '+fold)
                packet=session['plans'][fold]['origin_packets']['absolute_time'];require(job['data']==packet['path'] and job['data_sha256']==packet['sha256'],'Independent absolute-Time origin packet '+fold)
                z=np.load(job['data'],allow_pickle=False);require(set(z.files)=={'fit_x','fit_y','fit_ids','query_x','query_ids'} and not(set(z['fit_ids'])&set(z['query_ids'])),'Worker physical query-y absence '+fold)
                require(np.isnan(z['fit_x'][:,23]).all() and np.isnan(z['query_x'][:,23]).all(),'ParentTime physically absent in independent geometry '+fold)
                fit_indices=[mapping[str(v)] for v in z['fit_ids']];query_indices=[mapping[str(v)] for v in z['query_ids']]
                require(same(z['fit_x'][:,:22],official_x[fit_indices]) and same(z['query_x'][:,:22],official_x[query_indices]),'Exact official raw22 feature/actual role mapping '+fold)
                oy=fit_targets_only(z['fit_ids']);require(same(oy,z['fit_y']),'Only actual FIT labels exact to official samples '+fold)
                m=pickle.loads((out/'model.pkl').read_bytes());cp=pickle.loads((out/'checkpoint.pkl').read_bytes());order=np.argsort(z['fit_ids'],kind='stable')
                require(cp['schema']==SCHEMA and cp['identity']==dict(data_sha256=job['data_sha256'],sources=sources,stage='inner',fold=fold,config=job['config'],seed=job['seed']),'Existing complete checkpoint schema/source/data role '+fold)
                require(m.config==r['config'] and cp['model'].config==m.config and m.completed_steps==cp['completed_steps']==step,'Selected immutable model/checkpoint budget '+fold)
                require(np.array_equal(m.fit_ids,z['fit_ids']) and np.array_equal(m.query_ids,z['query_ids']) and np.array_equal(m.memory_ids,z['fit_ids'][order]),'Real FIT memory/query identities exact '+fold)
                require(same(m.memory_x,z['fit_x'][order]) and same(m.memory_y,z['fit_y'][order]) and same(m.unit,z['fit_y'].mean(0)),'Canonical memory/raw FIT targets/unit exact '+fold)
                require(not(set(m.memory_ids)&set(z['query_ids'])),'All heldoutquery physically absent from memory '+fold)
                target=torch.tensor(z['fit_y'][order,1:2]/m.unit[1],dtype=torch.float32);require(torch.equal(target,m.memory_target),'Absolute target literal values equal actual FIT Time/unit '+fold)
                pre=Preprocessor().fit(z['fit_x']);pz,pc=pre.transform(z['fit_x'][order]);require(pre.digest()==m.pre.digest()==r['preprocessing_sha256'] and torch.equal(pz,m.memory_z) and torch.equal(pc,m.memory_cat),'FIT-only preprocessing and memory tensors reproducible '+fold)
                param=state_hash(m.net.state_dict());require(param==r['latest_parameter_sha256']==cp['parameter_sha256']==state_hash(cp['model'].net.state_dict()),'Selected feature parameters exact '+fold)
                require(tree_hash(cp['optimizer'])==cp['optimizer_tree_sha256']==r['optimizer_tree_sha256'] and tree_hash((cp['numpy_rng'],cp['torch_rng']))==cp['rng_tree_sha256']==r['rng_tree_sha256'],'Saved AdamW and RNG state digest exact without updating '+fold)
                require(not m.net.training and m.key_cache is not None and m.key_cache_parameter_sha256==param,'Saved canonical FIT keycache bound to selected eval parameters '+fold)
                reproduced=torch.cat([m.net.encode(m.memory_z[i:i+128],m.memory_cat[i:i+128]) for i in range(0,len(m.memory_ids),128)])
                require(torch.equal(reproduced,m.key_cache),'Original128batch canonical FIT keycache bitexact '+fold)
                saved=np.load(out/'prediction.npz',allow_pickle=False);require(np.array_equal(saved['query_ids'],z['query_ids']),'Saved heldout IDs exact '+fold)
                prediction=m.predict(z['query_x'],z['query_ids']);require(same(prediction,saved['prediction']) and same(prediction[:,0],z['query_x'][:,22]),'Existing constant decoder savedmean/oldIron bitexact '+fold)
                grouping=np.concatenate([m.predict(z['query_x'][i:i+17],z['query_ids'][i:i+17]) for i in range(0,len(z['query_ids']),17)])
                require(np.allclose(grouping,prediction,rtol=1e-7,atol=1e-5),'Declared FP32 encoder querygroup numerical tolerance '+fold)
                qz,qcat=m.pre.transform(z['query_x'][:64]);qkey=m.net.encode(qz,qcat);value,weights=literal_kernel(qkey,m.key_cache,m.memory_target);value2,weights2=literal_kernel(qkey,m.key_cache,m.memory_target)
                require(torch.equal(weights,weights2) and torch.equal(value,value2) and same(m.decode(z['query_x'][:64],value.numpy()),prediction[:64]),'Literal weights and original64query mean decode bitexact '+fold)
                mass=float(torch.max(torch.abs(weights.sum(1)-1)));require(mass<1e-12 and float(weights.min())>=0,'Literal positive unit probability mass '+fold)
                require(state_hash(m.net.state_dict())==param and sha(out/'model.pkl')==artifact['model.pkl'] and sha(out/'checkpoint.pkl')==artifact['checkpoint.pkl'] and torch.equal(m.key_cache,reproduced),'No selected model/cache/file mutation '+fold)
                for kind,ref in session['historical_source_refs'][fold].items():
                    require(sha(ref['result'])==ref['result_sha256'] and sha(ref['prediction'])==ref['prediction_sha256'],'Strong actual samefold artifact '+fold+' '+kind)
                    cr=read(ref['result']);phase=Path(ref['result']).parents[2];cs=read(phase/'SESSION.json');actual=cr['source_hashes'] if kind=='C063' else cr['sources'];require(cr['stage']=='inner' and cr['fold']==fold and actual==cs['sources'],'Strong actual source session role '+fold+' '+kind)
                    for n,h in actual.items():require(sha(Path(cs['snapshot'])/n)==h,'Strong actual frozen source '+fold+' '+kind)
                    pr=np.load(ref['prediction'],allow_pickle=False);require(np.array_equal(pr['query_ids'],z['query_ids']),'Strong actual query IDs '+fold+' '+kind)
                    if kind=='T2':require(same(pr['prediction'][:,0],z['query_x'][:,22]),'Frozen oldIron matches actual samefold T2 control '+fold)
                    controls[fold+'|'+kind]=dict(RESULT_path=ref['result'],RESULT_sha256=ref['result_sha256'],prediction_path=ref['prediction'],prediction_sha256=ref['prediction_sha256'],
                        SESSION_path=str(phase/'SESSION.json'),SESSION_sha256=sha(phase/'SESSION.json'),actual_frozen_sources=actual,same_query_ID_sha256=arraysha(pr['query_ids']),same_fold_inner_role=True)
                rows.append(dict(fold=fold,completed_steps=step,source_RESULT_path=str(out/'RESULT.json'),source_RESULT_sha256=sha(out/'RESULT.json'),model_path=str(out/'model.pkl'),checkpoint_path=str(out/'checkpoint.pkl'),artifact_hashes=artifact,
                    packet_path=job['data'],packet_sha256=job['data_sha256'],packet_schema=list(z.files),query_y_physically_absent=True,FIT_rows=len(z['fit_ids']),query_rows=len(z['query_ids']),
                    FIT_ID_sha256=arraysha(z['fit_ids']),query_ID_sha256=arraysha(z['query_ids']),memory_ID_sha256=arraysha(m.memory_ids),actual_official_FIT_labels_exact=True,unit=m.unit.tolist(),
                    schema=cp['schema'],config=m.config,feature_keys_shape=list(m.key_cache.shape),keycache_sha256=arraysha(m.key_cache.numpy()),parameter_sha256=param,preprocess_sha256=m.pre.digest(),
                    model_structure=dict(label_free=True,numerical_features=21,real_category=True,feature_blocks=2,block_dim=32,heads=4,CLS_states=2,key_dimension=64,no_label_embedding=True,no_ICL_or_trainable_output_head=True),
                    parent_Time_NaN=True,oldIron_exact=True,saved_constant_forward_bitexact=True,canonical128FITkeycache_bitexact=True,literal64query_weights_and_decode_bitexact=True,
                    probability_mass_max_abs_error=mass,minimum_probability=float(weights.min()),query_group_max_abs_error=float(np.max(np.abs(grouping-prediction))),query_group_tolerance=dict(rtol=1e-7,atol=1e-5),optimizer_updates=0))
        record=dict(passed=True,schema='three_fixed_RNC_geometry_official_FIT_constant_decoder_binding_v1',created_UTC=datetime.now(timezone.utc).isoformat(),
            rank_SESSION_path=str(GEOM/'SESSION.json'),rank_SESSION_sha256=sha(GEOM/'SESSION.json'),frozen_sources=sources,pre_fixed_geometries=TARGETS,
            official_train_archive_path=str(OFFICIAL),official_train_archive_sha256=sha(OFFICIAL),official_feature_names=names,official_samples_path=str(SAMPLES),official_samples_sha256=sha(SAMPLES),
            official_archive_y_member_opened=False,official_CSV_numeric_labels_only_allowed_FIT_rows=True,nonFIT_query_labels_not_converted_or_used=True,
            actual_geometries=rows,actual_samefold_strong_control_roles=controls,strong_control_roles_verified=12,
            saved_existing_constant_forwards=3,canonical_FIT_cache_reproductions=3,no_new_local_response=True,optimizer_updates=0,new_training=0,
            metric_or_outer_truth_file_reads=0,original689_orofficial_feedback_reads=0,model_source_STATE_or_resource_changed=False,no_new_effectiveness_or_candidate_claim=True,
            audit_source_sha256=sha(__file__),elapsed_seconds=time.monotonic()-started)
        receipt=OUT/'ROOT_DATA_BINDING_GATE.json';write(receipt,record);print(json.dumps(dict(passed=True,receipt=str(receipt),sha256=sha(receipt),saved_existing_forwards=3,optimizer_updates=0),ensure_ascii=False))
    except Exception:write(OUT/'ROOT_DATA_BINDING_GATE_FAILED.json',dict(traceback=traceback.format_exc(),rows=rows,optimizer_updates=0,selected_model_files_not_modified=True));raise
if __name__=='__main__':run()
