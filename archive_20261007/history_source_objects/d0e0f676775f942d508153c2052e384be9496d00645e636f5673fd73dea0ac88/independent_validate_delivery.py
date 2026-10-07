"""Independent delivery receipt; invoked only after root freezes all archives."""
from pathlib import Path
from datetime import datetime, timezone
import csv, hashlib, json, math, os, shutil, subprocess, time, uuid, zipfile

ROOT = Path(__file__).resolve().parent
TEAM = 'AIC-2026-53177580-求放过-复赛-张一涵'
CODE = 'AIC-2026-53177580-算法代码'
MODELS = 'AIC-2026-53177580-模型文件与运行环境'
RESULTS = 'AIC-2026-53177580-赛题结果文档'
EXPECT = 'bab16175ba0dc8e921c55b65537e17e66aaf0c144f77b51f935f4cab51c0eb28'
EXPECT_INNER = 'a0ce055e2491d85ee1b7bc9029e36401bda9f284b4ee566b9a651da2c1deca1c'
PY = Path(r'D:\AI+钢铁5\评审复现_精简包从零_20261007_163655_fa3c5b\venv\Scripts\python.exe')
NAMES = ['AIC-2026-53177580-求放过-复赛-作品材料.zip',
         'AIC-2026-53177580-训练好的模型参数文件.zip',
         'AIC-2026-53177580-可复现训练脚本及推理代码.zip']

def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def archive_map(p):
    with zipfile.ZipFile(p) as z:
        assert z.testzip() is None
        names = [n for n in z.namelist() if not n.endswith('/')]
        assert len(names) == len(set(names))
        assert all(n.startswith(TEAM+'/') for n in names)
        return {n.removeprefix(TEAM+'/'): hashlib.sha256(z.read(n)).hexdigest() for n in names}

archives = [ROOT/n for n in NAMES]
full, params, source = [archive_map(p) for p in archives]
shared = {n: h for n,h in full.items() if n.startswith(CODE+'/') or n.startswith(MODELS+'/')}
assert not set(params)&set(source)
assert params|source == shared
assert not any(Path(n).suffix.lower() in ('.pt','.joblib') for n in source)
assert not any(Path(n).suffix.lower() == '.py' for n in params)
parameter_names = [n for n in full if Path(n).suffix.lower() in ('.pt','.joblib')]
assert len(parameter_names) == 229
assert all(n in params for n in parameter_names)
before = json.loads((ROOT/'evidence'/'BEFORE_MANIFEST.json').read_text('utf-8'))
original_parameters = [n for n in before if Path(n).suffix.lower() in ('.pt','.joblib')]
assert len(original_parameters)==48 and all(full[n]==before[n] for n in original_parameters)
assert full[RESULTS+'/result.csv']==EXPECT
assert full[RESULTS+'/求放过_bf_tap_predict_round2.zip']==EXPECT_INNER
report = json.loads((ROOT/'evidence'/'independent_report_review.json').read_text('utf-8'))
assert report['passed'] and report['all_four_pages_independently_visually_reviewed']
assert report['body_han']>=3000 and not report['external_project_includes']
for suffix in ('pdf','docx','tex'):
    assert full['AIC-2026-53177580-技术方案.'+suffix]==report[suffix+'_sha256']

fresh = ROOT/('independent_fresh_parameters_'+datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6])
assert not fresh.exists()
(fresh/'evidence').mkdir(parents=True)
excluded = []
def reference(name):
    return (Path(name).suffix.lower() in ('.npy','.npz','.csv') or name.startswith(RESULTS+'/') or
            name.startswith(MODELS+'/time/poolT/') or
            name in [MODELS+'/time/experts_full_time.npz', MODELS+'/time/e235_time_package_result.csv',
                     MODELS+'/inputs/e235_iron.txt', MODELS+'/inputs/time_level_anchor_E235xmed18120.csv'])
with zipfile.ZipFile(archives[0]) as z:
    for n in z.namelist():
        if n.endswith('/'):continue
        rel=n.removeprefix(TEAM+'/')
        if reference(rel):excluded.append(rel);continue
        out=fresh/'unpacked'/n
        assert out.resolve().is_relative_to((fresh/'unpacked').resolve())
        out.parent.mkdir(parents=True,exist_ok=True);out.write_bytes(z.read(n))
package=fresh/'unpacked'/TEAM
assert all(not (package/n).exists() for n in excluded)
assert sum(n.startswith(MODELS+'/time/poolT/') and n.endswith('.npy') for n in excluded)==40
assert not any(p.suffix.lower() in ('.npy','.npz','.csv') for p in package.rglob('*') if p.is_file())
assert not (package/MODELS/'time'/'experts_full_time.npz').exists()
(fresh/'data').mkdir()
for name in ('test_samples.csv','test_features.csv'):
    shutil.copyfile(ROOT/'data'/name, fresh/'data'/name)
assert not any((fresh/'data'/n).exists() for n in ('train_samples.csv','train_features.csv'))
(fresh/'guard').mkdir();shutil.copyfile(ROOT/'guard'/'sitecustomize.py',fresh/'guard'/'sitecustomize.py')
with (fresh/'guard'/'sitecustomize.py').open('a',encoding='utf-8') as f:
    f.write("\n# Independent inference-only guard; applies to package-defined train paths.\n")
    f.write("def _no_training_profile(frame,event,arg):\n    if event=='call' and frame.f_code.co_name in {'fit','fit_predict','_stage','read_train','train'} and os.path.normcase(os.path.abspath(frame.f_code.co_filename)).startswith(os.path.join(_root,'unpacked')):\n        _record('denied_training_call',frame.f_code.co_filename+':'+frame.f_code.co_name)\n        raise RuntimeError('Training call forbidden during parameter-only verification')\n    return _no_training_profile\nsys.setprofile(_no_training_profile)\n")
env=os.environ.copy();env.update(COLD_AUDIT_ROOT=str(fresh),AUDIT_VENV=str(PY.parent.parent),PYTHONPATH=str(fresh/'guard'),PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
cmd=[str(PY),'-X','utf8','-B',str(package/CODE/'reproduce_end_to_end.py'),'--data-dir',str(fresh/'data'),'--mode','weights','--work',str(fresh/'parameter_output')]
t0=time.perf_counter();run=subprocess.run(cmd,cwd=fresh,env=env,capture_output=True,text=True,encoding='utf-8',errors='replace')
(fresh/'evidence'/'command.json').write_text(json.dumps(cmd,ensure_ascii=False,indent=2),'utf-8')
(fresh/'evidence'/'stdout.log').write_text(run.stdout,'utf-8');(fresh/'evidence'/'stderr.log').write_text(run.stderr,'utf-8')
assert run.returncode==0, 'Inference failed: '+run.stderr[-4000:]+'\n'+run.stdout[-1000:]
generated=fresh/'parameter_output'/'result.csv'
assert digest(generated)==EXPECT
with generated.open(encoding='utf-8-sig',newline='') as f:
    reader=csv.DictReader(f);assert reader.fieldnames==['sample_id','pred_tap_iron','pred_tap_time_len'];rows=list(reader)
with (fresh/'data'/'test_samples.csv').open(encoding='utf-8-sig',newline='') as f:ids=[r['sample_id'] for r in csv.DictReader(f)]
assert len(rows)==322 and len(set(r['sample_id'] for r in rows))==322
assert [r['sample_id'] for r in rows]==ids
assert all(math.isfinite(float(r[k])) and float(r[k])>0 for r in rows for k in ('pred_tap_iron','pred_tap_time_len'))
expert=json.loads((fresh/'parameter_output'/'parameter_experts'/'PREDICT_WEIGHTS_REPORT.json').read_text('utf-8'))
assert expert['member_count']==181 and expert['matrix_shape']==[181,322] and expert['sample_ids']==ids
assert not expert['fit_called'] and not expert['reference_predictions_read'] and expert['all_models_frozen']
manifest=json.loads((package/MODELS/'time'/'weights'/'MODEL_MANIFEST.json').read_text('utf-8'))
assert manifest['complete_181'] and manifest['member_count']==len(manifest['entries'])==181
assert all(digest(package/MODELS/'time'/'weights'/e['checkpoint'])==e['sha256'] for e in manifest['entries'])
assert all(expert['test_input_csv_sha256'][n]==manifest['official_csv_sha256'][n] for n in expert['test_input_csv_sha256'])
events=[json.loads(line) for line in (fresh/'evidence'/'isolation_events.jsonl').read_text('utf-8').splitlines()]
assert any(e['event']=='guard_active' for e in events)
assert not any(e['event'] in ('denied_training_call','denied_external_open','denied_network') for e in events)
receipt={'passed':True,'fresh_parameter_inference_passed':True,'reference_prediction_caches_absent':True,
         'training_tables_absent':True,'csv_sha256':EXPECT,'inner_result_zip_sha256':EXPECT_INNER,
         'main_archive_sha256':digest(archives[0]),'main_archive_path':str(archives[0]),
         'archives':[{'path':str(p),'sha256':digest(p),'file_count':len(m)} for p,m in zip(archives,[full,params,source])],
         'main_archive_file_count':len(full),'parameter_or_preprocessor_files':229,'new_final_expert_parameters':181,
         'all_original_48_parameters_unchanged':True,'split_archives_disjoint':True,'split_union_equals_main_code_model_tree':True,
         'split_content_hashes_identical_to_main':True,'shared_file_count':len(shared),
         'fresh_audit_root':str(fresh),'reference_outputs_excluded_from_fresh_extract':excluded,
         'test_only_data_directory':str(fresh/'data'),'command':cmd,'returncode':run.returncode,'inference_seconds':time.perf_counter()-t0,
         'guard_training_calls_blocked':True,'guard_network_and_old_workspaces_blocked':True,'guard_event_count':len(events),
         '181_model_fresh_predictions_shape':[181,322],'sample_order_exact':True,'finite_positive':True,
         'report_review':report,'README_sha256':full['AIC-2026-53177580-README.md'],
         'scope':'Fresh parameter inference only; no training by independent reviewer, original materials read-only. Old research unavailable via Python audit guard; not OS/container-level isolation.',
         'unverified_external_actions':['platform highest-score receipt association','drive upload/access'],
         'created_utc':datetime.now(timezone.utc).isoformat()}
assert all(digest(p)==receipt['archives'][i]['sha256'] for i,p in enumerate(archives))
(ROOT/'evidence'/'independent_final_delivery_review.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n','utf-8')
print(json.dumps({k:receipt[k] for k in ('passed','fresh_parameter_inference_passed','reference_prediction_caches_absent','training_tables_absent','csv_sha256','main_archive_sha256','fresh_audit_root','inference_seconds')},ensure_ascii=False,indent=2))
