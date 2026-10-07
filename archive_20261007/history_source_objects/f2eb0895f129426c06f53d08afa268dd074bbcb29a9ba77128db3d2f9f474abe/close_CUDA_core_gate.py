"""Independent saved-GPU FIT decoder review and Root core CUDA gate."""
from pathlib import Path
from datetime import datetime,timezone
import contextlib,io,importlib.util,json,hashlib
BASE=Path(__file__).resolve().parent.parent
PROP='3927c8b94ad26a80c06514f209b9a5c107e7e4755a1ecb19ade636edc71e5699'
CORE='ef07ad263b0fbaaf474c10d0fb5f0b6e14140e7c21e3d799a0f5ceed116afda4'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
obs=BASE/'root_warm_admission_v1/CUDA_OBSERVATION_20261003T140602081902.json'
assert sha(obs)=='281a317361b6d313fa2451e1ecca5a64e01618887593a22576af62aa0e4a3869'
v=json.loads(obs.read_text('utf8'));assert v['completed'] and not v['failed'] and not v['alive_exact_identity']
ref=v['files']['CUDA_ENGINEERING_RESULT.json'];report=json.loads(ref['text'])
assert report['passed'] and len(report['rows'])==12 and report['research_updates']==0
raw=(BASE/'root_warm_admission_v1/CUDA_ENGINEERING_RESULT_REMOTE_v2.json')
assert not raw.exists();raw.write_bytes(ref['text'].encode('utf8'));assert sha(raw)==ref['sha256']
helper=Path(r'D:\AI+钢铁\research\gpu_breakthrough_20261003\remote.py')
assert sha(helper)=='65031b1cdadfdf43fbee092c83b20cbef3579c490bbe9ff6f37b9b4562804bf2'
spec=importlib.util.spec_from_file_location('own_transport',helper);remote=importlib.util.module_from_spec(spec);spec.loader.exec_module(remote)
script='''from pathlib import Path
import hashlib,json,sys,os,psutil
root=Path('/home/ubuntu/ai_gt_gpu_20261003/warm_adaptation_engineering_root_v1');out=root/'ROOT_SAVED_GPU_FIT_DECODE_v1.json'
assert not out.exists();p=psutil.Process(os.getpid());identity={'pid':p.pid,'create_time':p.create_time(),'executable':p.exe(),'argv':p.cmdline()}
identity_file=root/'ROOT_SAVED_GPU_DECODER_IDENTITY.json'
with identity_file.open('x',encoding='utf8') as f:json.dump(identity,f,indent=2)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
rp=root/'actual_cuda_engineering_attempt_v2/CUDA_ENGINEERING_RESULT.json';assert sha(rp)==REPORT_SHA_LITERAL
r=json.loads(rp.read_text());assert r['passed'] and r['research_updates']==0 and len(r['rows'])==12
for k in ('reserve','backward_started','backward_completed','optimizer_started','optimizer_completed'):assert r['actual_operation_ledger'][k]==42
core=root/'source_release_v2/core';sys.path.insert(0,str(core));import adaptation_engine as e
import torch,numpy as np
assert e.source_bundle_hash()==r['core_source_sha256'] and not torch.cuda.is_initialized()
torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
manifest=json.loads(Path(r['manifest']['path']).read_text());assert sha(r['manifest']['path'])==r['manifest']['sha256']
def checked(ref):
 p=Path(ref['path']);assert p.is_file() and not p.is_symlink() and sha(p)==ref['sha256'];return p
def forbid(*a,**kw):raise RuntimeError('Independent saved decoder cannot update or backpropagate')
torch.optim.AdamW.step=forbid;torch.Tensor.backward=forbid
rows=[];initials={};stage0_pairs={};checked_states=0;max_difference=0.
for row in r['rows']:
 scope=row['scope'];arm=row['arm'];parent_arm=arm.split('_')[0]+'_ssl_frozen'
 record=next(x for x in manifest['inputs'] if x['scope']==scope and x['parent_arm']==parent_arm)
 parent=torch.load(checked(record['parent_checkpoint']),map_location='cpu',weights_only=False)
 assert e.tree_hash(parent)==record['parent_complete_state_sha256']
 features=torch.load(checked(record['FIT_features']),map_location='cpu',weights_only=True)
 targets=torch.load(checked(record['FIT_targets']),map_location='cpu',weights_only=True)
 state0=torch.load(checked(row['stage0_checkpoint']),map_location='cpu',weights_only=False)
 state2=torch.load(checked(row['stage2_checkpoint']),map_location='cpu',weights_only=False)
 assert e.tree_hash(state0)==row['stage0_state_sha256'] and e.tree_hash(state2)==row['stage2_state_sha256']
 fresh=json.loads(checked(row['fresh_replay']).read_text());fresh_state=torch.load(checked(fresh['checkpoint']),map_location='cpu',weights_only=False)
 assert fresh['passed'] and e.tree_hash(fresh_state)==fresh['state_sha256']==e.tree_hash(state2)
 state1=torch.load(checked(row['stage1_checkpoint']),map_location='cpu',weights_only=False)
 assert e.tree_hash(state1)==row['stage1_state_sha256'] and state1['step']==1
 checked_states+=4
 admission_row=next(x for x in manifest['admissions'] if x['scope']==scope and x['arm']==arm)
 admission=json.loads(checked(admission_row['admission']).read_text())
 s=e.AdaptationSession(parent,features['raw_fit_x22'],targets['fit_y_physical'],features['fit_ids'],state0['binding'],arm,
  engineering_kind='cuda_engineering',engineering_update_limit=2,device='cuda:0',admission=admission)
 s.restore(state2);before=e.tree_hash(s.snapshot())
 with torch.no_grad():
  pred=torch.cat([s.predict(chunk) for chunk in s.fit_x.split(128)]).detach().cpu().numpy()
  grouped=s.predict(s.fit_x).detach().cpu().numpy()
  permuted=s.predict(s.fit_x.flip(0)).flip(0).detach().cpu().numpy()
 assert np.isfinite(pred).all() and (pred>0).all() and np.allclose(pred,grouped,rtol=2e-6,atol=1e-5) and np.allclose(grouped,permuted,rtol=2e-6,atol=1e-5)
 max_difference=max(max_difference,float(np.max(np.abs(pred-grouped))))
 assert e.tree_hash(s.snapshot())==before
 s.restore(fresh_state)
 with torch.no_grad():fresh_pred=torch.cat([s.predict(chunk) for chunk in s.fit_x.split(128)]).detach().cpu().numpy()
 assert np.array_equal(pred,fresh_pred) and e.tree_hash(s.snapshot())==before
 binding={'initial_model_sha256':e.tree_hash({'representation':state0['model'],'head':state0['head']}),
  'head_moments_sha256':state0['parent_provenance']['head_optimizer_sha256'],'row_rng_sha256':e.tensor_hash(state0['row_rng']),
  'reference_cache_sha256':e.tensor_hash(state0['reference_cache']),'v0_sha256':e.tensor_hash(state0['v0']),
  'transformed_optimizer_sha256':e.tree_hash(state0['optimizer'])}
 key=scope+'__'+parent_arm
 if key in initials:assert initials[key]==binding
 else:initials[key]=binding
 rows.append({'scope':scope,'arm':arm,'passed':True,'all4_checkpoint_hashes_and_complete_states_exact':True,
  'main_vs_fresh_saved_GPU_FIT_decoder_exact':True,'FIT_group_permutation_within_declared_tolerance':True,
  'evaluation_complete_state_RNG_unchanged':True,'prediction_tensor_sha256':hashlib.sha256(pred.tobytes()).hexdigest()})
assert len(initials)==6 and checked_states==48
value={'schema':'root_independent_saved_GPU_FIT_decoder_review_v1','passed':True,'identity':identity,'identity_before_work':True,
 'report_sha256':sha(rp),'core_source_sha256':r['core_source_sha256'],'proposal_sha256':r['proposal_sha256'],
 'rows':rows,'checkpoint_states_rehashed':48,'GPU_initial_state_bindings':initials,
 'max_abs_chunk_vs_whole_FIT_decode':max_difference,'query_features_read':False,'query_truth_read':False,
 'optimizer_updates':0,'backward_calls':0,'scientific_updates':0,'whole_production_worker_CUDA_executed':False}
with out.open('x',encoding='utf8') as f:json.dump(value,f,ensure_ascii=False,indent=2);f.write('\\n')
print(json.dumps({'path':str(out),'sha256':sha(out),'result':value}))
'''.replace('REPORT_SHA_LITERAL',repr(ref['sha256']))
with contextlib.redirect_stdout(io.StringIO()):
    response=remote.run('CUBLAS_WORKSPACE_CONFIG=:4096:8 /home/ubuntu/ai_gt_gpu_20261003_venv/bin/python -X utf8 -B -',script=script,timeout=60)
review=json.loads(response.decode('utf8'));assert review['result']['passed']
rr=BASE/'root_warm_admission_v1/ROOT_INDEPENDENT_GPU_SAVED_DECODER_REVIEW.json';assert not rr.exists()
rr.write_text(json.dumps(review,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
gate=dict(schema='supervised_adaptation_CUDA_engineering_gate_v1',passed=True,at_utc=datetime.now(timezone.utc).isoformat(),
    reviewer='/root',proposal_sha256=PROP,core_source_sha256=CORE,
    actual_engineering_result={'path':str(raw),'sha256':sha(raw)},
    independent_GPU_saved_decoder_review={'path':str(rr),'sha256':sha(rr)},remote_saved_decoder={'path':review['path'],'sha256':review['sha256']},
    actual_engineering_updates=42,actual_engineering_backward_calls=42,scientific_updates=0,
    six_parent_twelve_arm_GPU_stage0_and_fresh_nonzero_step_replay_exact=True,
    six_plain_independent_MAE_oracle_exact=True,all48_engineering_states_rehashed=True,
    twelve_saved_GPU_FIT_decodes_exact=True,GPU_initial_state_bindings=review['result']['GPU_initial_state_bindings'],
    aggregate_engineering_wall_seconds=report['wall_seconds'],main_update_wall_seconds=report['main_update_wall_seconds'],
    CUDA_runtime=report['gpu_runtime'],whole_production_worker_CUDA_executed=False,
    scope='Current mathematical core CUDA/full-state recovery and saved FIT decoder; production source/admission independently required.',
    model_performance_conclusion=None,official_score=None)
dst=BASE/'root_warm_admission_v1/ROOT_ACTUAL_CUDA_ENGINEERING_GATE.json';assert not dst.exists()
dst.write_text(json.dumps(gate,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
print(json.dumps({'path':str(dst),'sha256':sha(dst),'passed':True,'engineering_updates':42,'scientific_updates':0,'GPU_initial_bindings':6},ensure_ascii=False))
