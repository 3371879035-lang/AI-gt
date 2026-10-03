"""Freeze personally read model-selected graph and runtime for one finite pair."""
from pathlib import Path
import datetime,hashlib,json,shutil
R=Path(__file__).resolve().parents[1]
P=R/'model_dream/after_latent_pool_feedback'
F=R/'model_dream/frozen_cross_moment_fccea6af28bc'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def put(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
peer_path=R/'model_dream/parent_world_causal_diagnostic/CROSS_MOMENT_ADAPTER_INDEPENDENT_REVIEW.json'
peer=read(peer_path)
if peer.get('blockers') != []:raise RuntimeError('Independent adapter review has unresolved or unspecified blockers')
if sha(peer_path)!='ff47e36cd20a732836a8644a779406109c61029ca9067194fda08c2fa46495b1':raise RuntimeError('Unread independent review revision')
if not all(peer['approval'].get(k) is True for k in ('source_approved','scientific_source_approved','engineering_source_approved')):raise RuntimeError('Independent source approval incomplete')
for rel,h in peer['source_hashes'].items():
 if sha(P/rel)!=h:raise RuntimeError('Independent reviewed source drift '+rel)
expected={'source.py':'84408fc55507bd4c8339adc58641b0bb47cf84bbe9550365437b6af254e872a9',
 'adapter/main.py':'58d9655d1fd8dc86ed1624b205e75b900e4df3eff9886e8244a395e401ace34d',
 'adapter/run.py':'fccea6af28bc22d9be772814e6cc8d4f16c74ddde73a0b9aa454177bc93bfc22'}
for rel,h in expected.items():
 if sha(P/rel)!=h:raise RuntimeError('Reviewed source drift '+rel)
manifest=read(P/'MANIFEST.json')
for item in manifest['files']:
 if sha(P/item['path'])!=item['sha256']:raise RuntimeError('Model manifest drift '+item['path'])
history_exceptions=[]
for n in ('HISTORY_BINDINGS.json','adapter/ANCESTRY_BINDINGS.json'):
 for item in read(P/n)['bindings']:
  actual=sha(item['path'])
  if actual!=item['sha256']:
   allowed=(n=='adapter/ANCESTRY_BINDINGS.json' and Path(item['path']).resolve()==(R/'reviews/PARENT_WORLD_DIAGNOSTIC_ROOT_RESULT_REVIEW.json').resolve()
    and item['sha256']=='3d87f04c14977ca6009d1ddb4424369583b93bdc5762ad57dd80985445707e61'
    and actual=='8057eb542165bcf39c8e3c7b50dc7782a46f79b761a3cf2de85df5068b0791a1')
   if not allowed:raise RuntimeError('History or runtime ancestry drift '+item['path'])
   history_exceptions.append(dict(path=str(Path(item['path']).relative_to(R)),historical_sha256=item['sha256'],current_sha256=actual,
    reason='Root completed independent186-check review and added alternate-world signed gap to root diagnostic review; exact source/data/aggregate unchanged',
    historical_source_record_preserved=True,current_audit_bound_separately=True))
protocol=read(P/'PROTOCOL.json')
assert protocol['arms']==['masked_cross_moment','active_cross_moment']
assert protocol['finite_budget']==dict(fit_calls=4,max_epochs_total=720,max_optimizer_updates=23040,fit_rows_cap=4096)
assert protocol['common']==dict(width=48,neighbors=32,seed=2026100307,max_epochs=180,patience=25,batch_size=128,lr=.001,weight_decay=.001,grad_clip=5.,epoch0_exact_parent=True)
tensor=read(P/'engineering/TENSOR_CONTRACT_REPORT.json')
assert tensor['checks_run']==23 and all(tensor['checks'].values()) and tensor['source_sha256']==expected['source.py']
assert tensor['actual_fits']==tensor['model_loads']==tensor['target_decodes']==0
mechanical=read(P/'adapter/GENERATED_REPLAY_REPORT.json')
assert mechanical['count']==40 and mechanical['actual_fit_calls']==mechanical['official_target_decodes']==mechanical['checkpoint_loads']==mechanical['child_launches']==0
assert all(mechanical['comparison_original_control'][k] for k in ('shared_terminal_bitwise','prediction_bitwise','curves_exact'))
assert mechanical['source_sha256']['main.py']==expected['adapter/main.py']
static=read(P/'adapter/ENGINEERING_SOURCE_REPORT.json')
assert all(static['static_assertions'].values()) and static['source_hashes']['run.py']==expected['adapter/run.py']
compact=read(R/'reviews/LATENT_POOL_PARENT_ROOT_BOUNDARY_COMPACT.json')
assert compact['check_count']==4678 and compact['failed']==[]
diagnostic=read(R/'reviews/PARENT_WORLD_DIAGNOSTIC_ROOT_RESULT_REVIEW.json')
assert diagnostic['actual_fit_calls']==diagnostic['outer_target_values_decoded']==0
names=['source.py','PROTOCOL.json','MODEL_DECISION.md','HISTORY_BINDINGS.json',
 'engineering/TENSOR_CONTRACT_REPORT.json','engineering/test_tensor_contracts.py',
 'adapter/main.py','adapter/run.py','adapter/resource_guard.py','adapter/cold_attempts.py',
 'adapter/execution_mutex.py','adapter/ENGINEERING_SOURCE_REPORT.json',
 'adapter/GENERATED_REPLAY_REPORT.json','adapter/ANCESTRY_BINDINGS.json','adapter/test_generated_adapter.py']
if F.exists():raise RuntimeError('Existing frozen directory: inspect exact process/START; never overwrite or relaunch')
F.mkdir()
for rel in names:
 target=F/rel;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(P/rel,target)
inputs=['data/dataset.npz','data/protocol.json','data/parents_w07/dev0/predictions.npz',
 'data/parents_w07/dev0/metadata.json','worker_template.py','service_objective/teacher_adapter.py']
audits=['reviews/LATENT_POOL_PARENT_ROOT_BOUNDARY_AUDIT.json','reviews/LATENT_POOL_PARENT_ROOT_BOUNDARY_COMPACT.json',
 'reviews/LATENT_POOL_RUNTIME_V3_INDEPENDENT_REVIEW.json','reviews/PARENT_WORLD_DIAGNOSTIC_ROOT_RESULT_REVIEW.json']
gate=dict(status='ROOT_APPROVED_ONE_PAIRED_INTERNAL_ENGINEERING',time=datetime.datetime.now(datetime.timezone.utc).isoformat(),
 helper_sha256=sha(F/'adapter/run.py'),source_files={n:sha(F/n) for n in names},
 input_bindings={n:sha(R/n) for n in inputs},audit_bindings={n:sha(R/n) for n in audits},
 independent_adapter_review_sha256=sha(peer_path),model_manifest_sha256=sha(P/'MANIFEST.json'),
 historical_ancestry_exceptions=history_exceptions,
 parent_recipe_hash=compact['parent_recipe_hash'],root_verified_fit_parent_row_excluded=True,root_verified_query_parent_excluded=True,
 budget=dict(fold='dev0',selection_calls=2,own_refit_calls=2,total_calls=4,epoch_cap=720,optimizer_update_cap=23040,no_automatic_fit_retry=True),
 generated_tensor_checks=23,generated_engineering_checks=40,
 generated_replay_limit='16row2epoch fixture; final run additionally checks immutable parent audit through stdlib; no full historical trajectory promise',
 scientific_scope='One reused dev0 internal presence-versus-mask pair; no outer target decode/score, no official reward',
 limitations=['48 gate coefficients active only in treatment; not identical active capacity',
 'Fixed label reversal is output reliance and need not preserve query weighted marginals; no causal accuracy certificate',
 'Parent size/membership/preprocessing/calibration shift remains; source does not fix it by construction',
 'Whole-fit label normalizer and supervised parameters are not literal pipeline LOO',
 'Actual current fresh cold and gate activation need real evidence; inherited code test is not current execution'],
 publication_private=['models','support data','actual gate coefficients','row predictions','row indices','submission CSV/ZIP'])
put(F/'adapter/ROOT_GATE.json',gate)
review=dict(status='ROOT_AND_INDEPENDENT_SOURCE_REVIEWED_FROZEN_NOT_LAUNCHED',time=gate['time'],
 frozen_directory=str(F.relative_to(R)),source_files=gate['source_files'],root_gate_sha256=sha(F/'adapter/ROOT_GATE.json'),
 independent_adapter_review_sha256=sha(peer_path),root_read_all_science_runtime_and_generated_tests=True,
 ancestry_current_except_one_historical_root_review=True,historical_ancestry_exceptions=history_exceptions,
 new_actual_fit_calls=0,generated_tensor_checks=23,generated_engineering_checks=40,
 scientific_scope=gate['scientific_scope'],limits=gate['limitations'])
put(R/'reviews/CROSS_MOMENT_ROOT_FREEZE_REVIEW.json',review)
print(json.dumps(dict(status=review['status'],directory=str(F),root_gate_sha256=review['root_gate_sha256']),ensure_ascii=False))
