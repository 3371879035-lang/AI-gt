import pathlib,json,hashlib,importlib.util,sys,os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import numpy as np,pandas as pd,torch
B=pathlib.Path(r'D:\AI+钢铁2\research\20261003_until11');H=pathlib.Path(r'D:\AI+钢铁2\research\20261001_until20');O=B/'line_parent_audit';C=H/'parent_engine/canonical'
def read(p):return json.loads(p.read_text('utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def mod(n,p):
 s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);sys.modules[n]=m;s.loader.exec_module(m);return m
cp=mod('audit_canonical',C/'canonical_parent.py');source,sourcehash=cp.source_contract();rt=mod('audit_runtime',source/'runtime.py');dist=mod('audit_warm_distribution',B/'data/warm_experts/source/distribution.py')
protocol=read(B/'data/protocol.json');assert sha(B/'data/dataset.npz')==protocol['dataset_sha256']
# Load only X/ids/names arrays; y is never materialized or accessed.
with np.load(B/'data/dataset.npz',allow_pickle=False) as z:X=z['X'];ids=z['ids'];names=z['names'].tolist()
def ih(a):return hashlib.sha256(np.asarray(a,dtype='<i8').tobytes()).hexdigest()
results=[]
for fold in ['dev0','dev1']:
 m=read(B/f'data/parents_w07/{fold}/metadata.json');w=read(B/f'data/warm_experts/{fold}/manifest.json');recipe=m['source_contract']['w07_recipe']
 with np.load(B/f'data/parents_w07/{fold}/predictions.npz',allow_pickle=False) as parent:
  for stage,trace_name,predkey in [('selection','selection_valid','selection_valid_pred'),('refit','outer_valid','valid_pred')]:
   warm=w[stage];tr=warm['fit_idx'];va=warm['query_idx'];t=next(t for t in m['fit_trace'] if t['stage']==trace_name)
   assert tr==t['fit_idx'] and va==t['eval_idx'] and not set(tr)&set(va)
   identity=cp.fingerprint({'fit':tr,'query':va,'dataset':protocol['dataset_sha256'],'recipe':cp.recipe_hash(cp.KIND,protocol)})
   assert identity==t['detail']['outer_fit']['canonical_fit']['identity'];cache=H/'cache/canonical_data/canonical_fits'/identity[:24];fm=read(cache/'FIT.json');assert fm['identity']==identity and fm['fit_labels_only'] and not fm['fitted_full_data_model_loaded']
   assert sha(cache/'models/ARTIFACT_MANIFEST.json')==fm['models_manifest_sha256']
   frame=pd.DataFrame(X[va],columns=names);frame.insert(0,'sample_id',ids[va]);canonical,parts=rt.predict_frame(frame,models=cache/'models',return_parts=True)
   preds={};weights=[]
   for e in warm['entries']:
    for p,h in [('checkpoint_path','checkpoint_sha256'),('metadata_path','metadata_sha256'),('source_path','source_sha256')]:assert sha(pathlib.Path(e[p]))==e[h]
    mm=read(pathlib.Path(e['metadata_path']));assert mm['fit_idx']==tr and mm['evaluation_labels_used'] is False
    z=torch.load(e['checkpoint_path'],map_location='cpu',weights_only=True);p=dist.validate_recipe(z['recipe']);net=dist._model(len(p['input_features']),np.ones((2,2)),z['cols'],p,z['seed']);net.load_state_dict(z['state_dict']);net.eval();arr=frame[p['input_features']].to_numpy(float);arr=(arr-np.asarray(z['center']))/np.asarray(z['scale'])
    with torch.no_grad():out=np.concatenate([net(torch.tensor(arr[i:i+p['batch_size']],dtype=torch.float32)).numpy() for i in range(0,len(arr),p['batch_size'])])
    preds[e['member_id']]=out[:,0,1] if out.ndim==3 else out[:,0];weights.append({k:e[k] for k in ['member_id','checkpoint_path','checkpoint_sha256','metadata_path','metadata_sha256','source_path','source_sha256']})
   matrix=np.asarray([preds[q['rebuilt_job']] if 'rebuilt_job' in q else parts['expert_times'][rt.SEEDS.index(q['seed'])] for q in recipe['members']]);roles=recipe['roles'];raw=.35*parts['actual_baseline_time']+.15*matrix[roles['base6']].mean(0)+.5*matrix[roles['top16']].mean(0)
   shift=t['detail']['calibration_shift_minutes'];replay=np.c_[canonical[:,0],raw-shift];expected=parent[predkey];delta=replay-expected
   am=read(cache/'models/ARTIFACT_MANIFEST.json');results.append(dict(fold=fold,stage=stage,query_count=len(va),fit_count=len(tr),fit_order_sha256=ih(tr),query_order_sha256=ih(va),fit_set_sha256=ih(sorted(tr)),query_set_sha256=ih(sorted(va)),identity=identity,canonical_cache=str(cache),canonical_models_sha256=am['models'],warm_models=weights,calibration_shift_minutes=shift,calibration_origin='recorded fit-only nested OOF constant; no query labels or parent values used to construct raw/fixed baseline',calibration_fit_exact_match=t['detail']['calibration_fit_idx']==tr,full_query_max_abs_delta_by_target=np.max(abs(delta),axis=0).tolist(),full_query_mean_abs_delta_by_target=np.mean(abs(delta),axis=0).tolist(),allclose_1e_8=bool(np.allclose(replay,expected,rtol=0,atol=1e-8)),fixed_baseline_prediction_range=[float(parts['actual_baseline_time'].min()),float(parts['actual_baseline_time'].max())],source_hashes=sourcehash,baseline_from_x=True,parent_used_only_for_final_comparison=True))
report=dict(status='PASS' if all(r['allclose_1e_8'] for r in results) else 'REPLAY_MISMATCH',no_training=True,query_labels_loaded=False,deployment_weights_loaded=False,thirteen_weights_normalized=False,results=results,script_sha256=sha(pathlib.Path(__file__)),model_interface_proposal='Serializable exact full function: six canonical + 13 warm additive bodies/heads, preserve original role coefficients; fixed baseline module loads bound V20Y, fold-local MDV2 preprocess/teacher/residual net/bounds and upstream expert, predicts arbitrary X using canonical runtime; fit-only scalar calibration buffer. Control initializes zero hidden messages and must replay W07. Intervention projects all19 body states into common tokens, jointly decodes/lifts messages into original head inputs; baseline remains an actual X->prediction frozen component. Fold matched train OOF needed for decoder training; no parent subtraction or index lookups. Requires root review before training.',gain_claim=None)
(O/'FULL_PARENT_REPLAY.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n','utf-8');print(json.dumps({'status':report['status'],'results':[{k:r[k] for k in ['fold','stage','query_count','full_query_max_abs_delta_by_target']} for r in results]}))
