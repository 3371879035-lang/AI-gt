"""Independent from the package assembler; only verifies after fresh training completes."""
from pathlib import Path
import ast, csv, hashlib, json, math, time, zipfile
import numpy as np
ROOT=Path(__file__).resolve().parent
P=json.loads((ROOT/'paths.json').read_text('utf-8'))
PKG=Path(P['package']);FULL=ROOT/'full_work';MODELS=PKG/'AIC-2026-53177580-模型文件'
def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path): return list(csv.reader(Path(path).open(encoding='utf-8-sig',newline='')))
def numeric(path): return np.array([[float(x) for x in row[1:]] for row in read(path)[1:]])
def inventory(path):
    return {f.relative_to(path).as_posix():{'sha256':digest(f),'size':f.stat().st_size} for f in path.rglob('*') if f.is_file()}
status=json.loads((ROOT/'evidence'/'runtime_status.json').read_text('utf-8'))
assert [r['mode'] for r in status['runs']]==['frozen','full','tests']
assert all(r['returncode']==0 and r['initially_absent'] for r in status['runs'])
full_start=status['runs'][1]['started']
reference=PKG/'AIC-2026-53177580-结果文档'/'result.csv'
rows=read(FULL/'result.csv')
ids=[r[0] for r in read(ROOT/'data'/'test_samples.csv')[1:]]
iron_ref=np.array([float(x) for x in (MODELS/'inputs'/'e235_iron.txt').read_text('utf-8').split()])
e235_ref=numeric(MODELS/'time'/'e235_time_package_result.csv')[:,1]
iron_new=numeric(FULL/'cold_iron'/'result.csv')[:,0]
e235_new=numeric(FULL/'e235'/'result.csv')[:,1]
keys=json.loads((MODELS/'time'/'expert_keys.json').read_text('utf-8'))
files=[FULL/'experts'/('%s_%s_%s.npy'%tuple(k)) for k in keys]
files += [FULL/'experts'/('poolT_base_%d.npy'%s) for s in range(500001,500041)]
pred=np.vstack([np.load(f,allow_pickle=False) for f in files])
with np.load(MODELS/'time'/'experts_full_time.npz',allow_pickle=False) as z:
    pred_ref=np.vstack([z['pool'],np.stack([np.load(MODELS/'time'/'poolT'/('t_%d.npy'%s),allow_pickle=False) for s in range(500001,500041)])])
pool=np.median(pred,axis=0);pool-=pool.mean()-e235_new.mean()
times=.70*e235_new+.30*pool;times-=times.mean()-126.24783052173914
assembled='sample_id,pred_tap_iron,pred_tap_time_len\n'+''.join('%s,%.10f,%.10f\n'%(sid,ir,tv) for sid,ir,tv in zip(ids,iron_new,times))
(ROOT/'independent_assembled.csv').write_text(assembled,encoding='utf-8',newline='')
rep=json.loads((FULL/'experts'/'RETRAIN_REPORT.json').read_text('utf-8'))
kit=FULL/'e235_train'/'research'/'user_requested_E235'/'MODEL_REPRODUCTION'
refit=json.loads((kit/'evidence'/'FULL_REFIT.json').read_text('utf-8'))
freeze=json.loads((kit/'DEPLOYMENT_FREEZE.json').read_text('utf-8'))
artifact_manifest=json.loads((kit/'E235_ARTIFACT_MANIFEST.json').read_text('utf-8'))
manifest_mismatch=[k for k,h in artifact_manifest.items() if digest(kit/k)!=h]
new_model=kit/'e235_model.joblib'
events_file=ROOT/'evidence'/'isolation_events.jsonl'
events=[json.loads(line) for line in events_file.read_text('utf-8').splitlines()] if events_file.exists() else []
before=json.loads((ROOT/'evidence'/'source_before.json').read_text('utf-8'))
pkg_before=json.loads((ROOT/'evidence'/'package_before.json').read_text('utf-8'))
environment=json.loads((ROOT/'evidence'/'runtime_environment.json').read_text('utf-8'))
tests=(ROOT/'logs'/'tests_run.log').read_text('utf-8')
iron_training=json.loads((FULL/'cold_model'/'TRAIN.json').read_text('utf-8'))
expected_members={}
for key,path in zip(keys,files[:len(keys)]):
    expected_members[str(path.resolve())]=(key[0],key[1] or 'base',int(key[2]))
for seed,path in zip(range(500001,500041),files[len(keys):]):
    expected_members[str(path.resolve())]=('poolT','base',seed)
reported_members={str(Path(r['out']).resolve()):(r['family'],r['variant'] or 'base',int(r['seed'])) for r in rep['rows']}
expert_calls=[]
for event in events:
    if event['event']!='guard_active' or not full_start<=event['time']<=status['runs'][1]['finished']: continue
    argv=ast.literal_eval(event['path'])
    if not argv or Path(argv[0]).name!='train_time_expert.py': continue
    args={argv[i]:argv[i+1] for i in range(1,len(argv),2)}
    expert_calls.append({'pid':event['pid'],'time':event['time'],
        'script':str(Path(argv[0]).resolve()),'data':str(Path(args['--data-dir']).resolve()),
        'out':str(Path(args['--out']).resolve()),
        'key':(args['--family'],args.get('--variant','base'),int(args['--seed']))})
observed_members={call['out']:call['key'] for call in expert_calls}
expected_script=Path(P['code'])/'time_pipeline'/'重训专家'/'train_time_expert.py'
gates={
'fresh_venv_without_system_site_packages':environment['new_venv'] and 'include-system-site-packages = false' in environment['pyvenv_cfg'],
'cpu_torch_exact':environment['torch']=='2.11.0+cpu' and environment['cuda_available'] is False,
'all_pipeline_exit_codes_zero':all(r['returncode']==0 for r in status['runs']),
'output_directories_initially_absent':all(r['initially_absent'] for r in status['runs'][:2]),
'header_exact':rows[0]==['sample_id','pred_tap_iron','pred_tap_time_len'],
'rows_322':len(rows)==323,
'ids_unique':len({r[0] for r in rows[1:]})==322,
'ids_match_raw_and_reference':[r[0] for r in rows[1:]]==ids==[r[0] for r in read(reference)[1:]],
'component_ids_match_raw':all([r[0] for r in read(FULL/d/'result.csv')[1:]]==ids for d in ['cold_iron','e235']),
'finite_positive':all(len(r)==3 and all(math.isfinite(float(x)) and float(x)>0 for x in r[1:]) for r in rows[1:]),
'181_new_outputs':len(files)==len(set(files))==181 and pred.shape==(181,322) and all(f.stat().st_mtime>=full_start for f in files),
'181_exact':np.array_equal(pred,pred_ref),
'expert_report_complete':rep['total']==rep['finished']==rep['identical']==181 and rep['all_identical'],
'181_actual_training_not_cache':len(rep['rows'])==181 and all(r.get('seconds') is not None and r['seconds']>0 for r in rep['rows']),
'expert_report_exact_unique_members':len(rep['rows'])==len(reported_members)==181 and reported_members==expected_members,
'181_exact_training_calls_in_full_window':len(expert_calls)==len(observed_members)==181 and observed_members==expected_members and all(call['data']==str((ROOT/'data').resolve()) and call['script']==str(expected_script.resolve()) for call in expert_calls),
'new_iron_model_and_training_record':all((FULL/'cold_model'/n).stat().st_mtime>=full_start for n in ['pipeline.joblib','TRAIN.json']),
'iron_training_record_binds_new_model_inputs':iron_training['model_sha256']==digest(FULL/'cold_model'/'pipeline.joblib') and iron_training['input_hashes']=={n:P['data_hashes'][n]['sha256'] for n in ['train_samples.csv','train_features.csv']} and iron_training['reference_predictions_read_for_training'] is False and iron_training['test_data_read_for_training'] is False,
'new_e235_model_and_training_record':new_model.stat().st_mtime>=full_start and (kit/'evidence'/'FULL_REFIT.json').stat().st_mtime>=full_start,
'e235_training_record_binds_new_model_and_boundary':refit['model_sha256']==digest(new_model) and refit['training_rows']==len(read(ROOT/'data'/'train_samples.csv'))-1 and refit['test_inputs_not_passed_to_training'] is True and refit['test_labels_used'] is False and refit['official_feedback_used'] is False,
'e235_refit_11_epochs':freeze['settings']['epochs']==11 and [r['epoch'] for r in refit['curves']]==list(range(12)),
'e235_new_manifest_valid':not manifest_mismatch,
'iron_predictions_exact':np.array_equal(iron_new,iron_ref),
'e235_predictions_exact':np.array_equal(e235_new,e235_ref),
'full_csv_byte_exact':(FULL/'result.csv').read_bytes()==reference.read_bytes(),
'frozen_csv_byte_exact':(ROOT/'frozen_work'/'result.csv').read_bytes()==reference.read_bytes(),
'independent_assembly_exact':assembled.encode('utf-8')==reference.read_bytes(),
'raw_data_unchanged':all(digest(ROOT/'data'/n)==v['sha256'] for n,v in P['data_hashes'].items()),
'extracted_package_unchanged':inventory(PKG)==pkg_before,
'original_source_zip_unchanged':digest(P['source_zip'])==P['source_zip_sha256']==before['source_zip']['sha256'],
'original_source_folder_unchanged':inventory(Path(P['original_package']))==before['files'],
'frozen_archive_unchanged':digest(P['frozen_source_zip'])==P['source_zip_sha256'],
'python_old_workspace_and_network_guard_active':len([e for e in events if e['event']=='guard_active'])>=181,
'no_denied_old_workspace_or_network_operations':not [e for e in events if e['event'].startswith('denied')],
'engineering_tests_13_passed_2_skipped':'13 passed, 2 skipped' in tests,
}
summary={'passed':all(gates.values()),'gates':gates,'zip_sha256':digest(P['source_zip']),
'full_csv_sha256':digest(FULL/'result.csv'),'frozen_csv_sha256':digest(ROOT/'frozen_work'/'result.csv'),
'independent_csv_sha256':digest(ROOT/'independent_assembled.csv'),'reference_csv_sha256':digest(reference),
'iron_max_abs_delta':float(np.abs(iron_new-iron_ref).max()),'e235_max_abs_delta':float(np.abs(e235_new-e235_ref).max()),
'181_max_abs_delta':float(np.abs(pred-pred_ref).max()),'expert_report':{k:v for k,v in rep.items() if k!='rows'},
'e235_new_model_sha256':digest(new_model),'e235_training_rows':refit['training_rows'],'e235_curves':refit['curves'],
'manifest_mismatch':manifest_mismatch,
'isolation_event_counts':{k:sum(e['event']==k for e in events) for k in set(e['event'] for e in events)},
'expert_calls_in_full_window':expert_calls,'iron_training':iron_training,
'runtime':status,'environment':environment,'verified_at':time.time(),
'boundary':'Fresh environment and fresh outputs. E235 uses supplied own-trained warm initialization and parent parameters; not a random rebuild of all ancestors. Guard is Python-level, not an OS container. No official score calculated.'}
(ROOT/'evidence'/'independent_verification.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({k:summary[k] for k in ['passed','gates','full_csv_sha256','iron_max_abs_delta','e235_max_abs_delta','181_max_abs_delta']},ensure_ascii=False,indent=2))
raise SystemExit(0 if summary['passed'] else 1)
