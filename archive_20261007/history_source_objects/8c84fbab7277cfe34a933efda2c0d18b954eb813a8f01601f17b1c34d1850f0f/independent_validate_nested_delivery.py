"""Read-only independent check of single outer ZIP containing two unchanged classification ZIPs."""
from pathlib import Path, PurePosixPath
from datetime import datetime, timezone
import csv, hashlib, io, json, math, os, shutil, subprocess, time, uuid, zipfile

ROOT=Path(__file__).resolve().parent
OLD=Path(r'D:\AI+钢铁5\双份模型补齐_20261007_2000')
TEAM='AIC-2026-53177580-求放过-复赛-张一涵'
CODE='AIC-2026-53177580-算法代码';MODELS='AIC-2026-53177580-模型文件与运行环境';RESULTS='AIC-2026-53177580-赛题结果文档'
MAIN='AIC-2026-53177580-求放过-复赛-作品材料.zip'
PARAM='AIC-2026-53177580-训练好的模型参数文件.zip'
SOURCE='AIC-2026-53177580-可复现训练脚本及推理代码.zip'
EXPECT='bab16175ba0dc8e921c55b65537e17e66aaf0c144f77b51f935f4cab51c0eb28'
INNER_RESULT='a0ce055e2491d85ee1b7bc9029e36401bda9f284b4ee566b9a651da2c1deca1c'
INNER_PARAM='42b5670be68822103e5cb8b546444c295e79d46d9a09acff24192071abd16ab8'
INNER_SOURCE='e9064a55c1a78255a9b9ffc063b6e25b31079253bdfcf622cb7bbf26228ec7c2'
PY=Path(r'D:\AI+钢铁5\评审复现_精简包从零_20261007_163655_fa3c5b\venv\Scripts\python.exe')
sha=lambda b:hashlib.sha256(b).hexdigest()
digest=lambda p:sha(Path(p).read_bytes())

def validate_members(z,root=None):
    assert z.testzip() is None
    names=[n for n in z.namelist() if not n.endswith('/')]
    assert len(names)==len(set(names))
    for n in names:
        p=PurePosixPath(n)
        assert not p.is_absolute() and '..' not in p.parts and '\\' not in n and ':' not in n
        if root is not None:assert p.parts[0]==root
    return names

def recursive_no_word_tex(data,depth=0):
    assert depth<=4
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for n in validate_members(z):
            assert PurePosixPath(n).suffix.lower() not in ('.doc','.docx','.tex')
            if n.lower().endswith('.zip'):recursive_no_word_tex(z.read(n),depth+1)

main_path=ROOT/MAIN;main_bytes=main_path.read_bytes();main_sha=sha(main_bytes)
recursive_no_word_tex(main_bytes)
with zipfile.ZipFile(io.BytesIO(main_bytes)) as z:
    outer_names=validate_members(z,TEAM)
    outer={n.removeprefix(TEAM+'/'):z.read(n) for n in outer_names}
assert set(outer)=={'AIC-2026-53177580-README.md','AIC-2026-53177580-技术方案.pdf',PARAM,SOURCE,RESULTS+'/result.csv',RESULTS+'/求放过_bf_tap_predict_round2.zip'}
assert sha(outer[PARAM])==INNER_PARAM and sha(outer[SOURCE])==INNER_SOURCE
assert sha(outer[RESULTS+'/result.csv'])==EXPECT and sha(outer[RESULTS+'/求放过_bf_tap_predict_round2.zip'])==INNER_RESULT
with zipfile.ZipFile(io.BytesIO(outer[RESULTS+'/求放过_bf_tap_predict_round2.zip'])) as z:
    assert validate_members(z)==['result.csv'];assert z.read('result.csv')==outer[RESULTS+'/result.csv']

inner_maps=[]
for key in (PARAM,SOURCE):
    with zipfile.ZipFile(io.BytesIO(outer[key])) as z:
        inner_maps.append({n.removeprefix(TEAM+'/'):sha(z.read(n)) for n in validate_members(z,TEAM)})
params,source=inner_maps
assert len(params)==238 and len(source)==131 and not set(params)&set(source)
with zipfile.ZipFile(OLD/MAIN) as z:
    assert digest(OLD/MAIN)=='89f4828190374ad3be4ea8f7aab0c00e8607839ce7a1a7a81cd3711e99db0d3c'
    old={n.removeprefix(TEAM+'/'):sha(z.read(n)) for n in validate_members(z,TEAM)}
shared={n:h for n,h in old.items() if n.startswith(CODE+'/') or n.startswith(MODELS+'/')}
assert len(shared)==369 and params|source==shared
all_parameters=[n for n in shared if Path(n).suffix.lower() in ('.pt','.joblib')]
assert len(all_parameters)==229 and all(n in params for n in all_parameters)
assert not any(Path(n).suffix.lower() in ('.pt','.joblib') for n in source)
new_experts=[n for n in shared if n.startswith(MODELS+'/time/weights/') and n.endswith('.pt')]
assert len(new_experts)==181
readme=outer['AIC-2026-53177580-README.md'].decode('utf-8-sig')
assert 'weights' in readme and PARAM in readme and SOURCE in readme
assert '.docx' not in '\n'.join(n for n in outer)

fresh=ROOT/('independent_nested_fresh_'+datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6]);assert not fresh.exists()
base=fresh/'unpacked';package=base/TEAM;(fresh/'evidence').mkdir(parents=True)
# Outer root is already present. Inner archives retain that same root, so the
# documented extraction target is its parent directory rather than team/team.
for rel,payload in outer.items():
    dest=package/rel;assert dest.resolve().is_relative_to(package.resolve())
    dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(payload)
# Execute the exact Python extraction code documented in README. The
# interpreter path and -B are audit-only substitutions, not layout changes.
extract_line=next(line for line in readme.splitlines() if line.startswith('python -X utf8 -c "from pathlib import Path;from zipfile import ZipFile;'))
extract_code=extract_line[len('python -X utf8 -c "'):-1]
expected_extract_code="from pathlib import Path;from zipfile import ZipFile;r=Path.cwd();names=['"+PARAM+"','"+SOURCE+"'];[(ZipFile(r/n).extractall(r.parent)) for n in names];assert (r/'"+CODE+"/reproduce_end_to_end.py').is_file();assert (r/'"+MODELS+"/time/weights/MODEL_MANIFEST.json').is_file();print('MERGED_OK:',r)"
assert extract_code==expected_extract_code
cmd=[str(PY),'-X','utf8','-B','-c',extract_code]
run=subprocess.run(cmd,cwd=package,capture_output=True,text=True,encoding='utf-8',errors='replace')
assert run.returncode==0,run.stderr
extract_cmds=[cmd]
(fresh/'evidence'/'README_extraction_stdout.log').write_text(run.stdout,'utf-8')
assert not (package/TEAM).exists()
assert all(digest(package/n)==h for n,h in shared.items())
quarantine=ROOT/'evidence'/('reference_quarantine_'+fresh.name);quarantine.mkdir(parents=True)
removed=[]
for p in list(package.rglob('*')):
    if not p.is_file():continue
    rel=p.relative_to(package).as_posix()
    if p.suffix.lower() in ('.npy','.npz','.csv') or p.name in (PARAM,SOURCE) or rel.startswith(RESULTS+'/') or rel==MODELS+'/inputs/e235_iron.txt':
        dest=quarantine/rel
        assert p.resolve().is_relative_to(package.resolve()) and dest.resolve().is_relative_to(quarantine.resolve()) and quarantine.resolve().is_relative_to(ROOT.resolve())
        dest.parent.mkdir(parents=True,exist_ok=True);shutil.move(p,dest);removed.append(rel)
assert not any(p.suffix.lower() in ('.npy','.npz','.csv','.zip') for p in package.rglob('*') if p.is_file())
(fresh/'data').mkdir()
data_source=ROOT/'data' if (ROOT/'data'/'test_samples.csv').exists() else OLD/'data'
for name in ('test_samples.csv','test_features.csv'):shutil.copyfile(data_source/name,fresh/'data'/name)
assert not any((fresh/'data'/n).exists() for n in ('train_samples.csv','train_features.csv'))
(fresh/'guard').mkdir();shutil.copyfile(OLD/'guard'/'sitecustomize.py',fresh/'guard'/'sitecustomize.py')
with (fresh/'guard'/'sitecustomize.py').open('a',encoding='utf-8') as f:
    f.write("\ndef _no_training_profile(frame,event,arg):\n    if event=='call' and frame.f_code.co_name in {'fit','fit_predict','_stage','read_train','train'} and os.path.normcase(os.path.abspath(frame.f_code.co_filename)).startswith(os.path.join(_root,'unpacked')):\n        _record('denied_training_call',frame.f_code.co_filename+':'+frame.f_code.co_name)\n        raise RuntimeError('Training forbidden in parameter-only validation')\n    return _no_training_profile\nsys.setprofile(_no_training_profile)\n")
env=os.environ.copy();env.update(COLD_AUDIT_ROOT=str(fresh),AUDIT_VENV=str(PY.parent.parent),PYTHONPATH=str(fresh/'guard'),PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
cmd=[str(PY),'-X','utf8','-B',str(package/CODE/'reproduce_end_to_end.py'),'--data-dir',str(fresh/'data'),'--mode','weights','--work',str(fresh/'parameter_output')]
t0=time.perf_counter();run=subprocess.run(cmd,cwd=package,env=env,capture_output=True,text=True,encoding='utf-8',errors='replace')
(fresh/'evidence'/'stdout.log').write_text(run.stdout,'utf-8');(fresh/'evidence'/'stderr.log').write_text(run.stderr,'utf-8')
assert run.returncode==0,run.stderr[-4000:]+'\n'+run.stdout[-1000:]
generated=fresh/'parameter_output'/'result.csv';assert digest(generated)==EXPECT
with generated.open(encoding='utf-8-sig',newline='') as f:
    reader=csv.DictReader(f);assert reader.fieldnames==['sample_id','pred_tap_iron','pred_tap_time_len'];rows=list(reader)
with (fresh/'data'/'test_samples.csv').open(encoding='utf-8-sig',newline='') as f:ids=[r['sample_id'] for r in csv.DictReader(f)]
assert len(rows)==322 and len({r['sample_id'] for r in rows})==322 and [r['sample_id'] for r in rows]==ids
assert all(math.isfinite(float(r[k])) and float(r[k])>0 for r in rows for k in ('pred_tap_iron','pred_tap_time_len'))
expert=json.loads((fresh/'parameter_output'/'parameter_experts'/'PREDICT_WEIGHTS_REPORT.json').read_text('utf-8'))
assert expert['member_count']==181 and expert['matrix_shape']==[181,322] and expert['sample_ids']==ids
assert not expert['fit_called'] and not expert['reference_predictions_read'] and expert['all_models_frozen']
manifest=json.loads((package/MODELS/'time'/'weights'/'MODEL_MANIFEST.json').read_text('utf-8'))
assert manifest['complete_181'] and manifest['member_count']==len(manifest['entries'])==181
assert all(digest(package/MODELS/'time'/'weights'/e['checkpoint'])==e['sha256'] for e in manifest['entries'])
assert all(expert['test_input_csv_sha256'][n]==manifest['official_csv_sha256'][n] for n in expert['test_input_csv_sha256'])
events=[json.loads(s) for s in (fresh/'evidence'/'isolation_events.jsonl').read_text('utf-8').splitlines()]
assert any(e['event']=='guard_active' for e in events)
assert not any(e['event'] in ('denied_training_call','denied_external_open','denied_network') for e in events)
# PDF textual/visual evidence is independent and bound to the final bytes.
report=json.loads((ROOT/'evidence'/'independent_pdf_review.json').read_text('utf-8'))
assert report['passed'] and report['all_pages_visually_reviewed'] and report['body_han']>=3000
assert report['pdf_sha256']==sha(outer['AIC-2026-53177580-技术方案.pdf'])
assert digest(main_path)==main_sha
receipt={'passed':True,'fresh_parameter_inference_passed':True,'main_archive_sha256':main_sha,
    'main_archive_path':str(main_path),'outer_file_count':len(outer),'outer_team_root':TEAM,
    'no_word_or_tex_recursive':True,'inner_parameter_zip_sha256':INNER_PARAM,'inner_source_zip_sha256':INNER_SOURCE,
    'inner_archives_bytewise_unchanged':True,'all_archive_CRC_passed':True,'safe_paths_checked':True,
    'split_archives_disjoint':True,'union_369_hashwise_equals_prior_main_code_model_tree':True,
    'parameter_or_preprocessor_count':229,'new_final_expert_parameters':181,'original_results_unchanged':True,
    'csv_sha256':EXPECT,'inner_result_zip_sha256':INNER_RESULT,'fresh_audit_root':str(fresh),
    'reference_prediction_caches_absent':True,'reference_quarantine_outside_guard_allowed_root':str(quarantine),
    'removed_reference_paths':removed,'training_tables_absent':True,'guard_network_old_workspaces_and_training_calls_blocked':True,
    'documented_extraction_commands_executed':extract_cmds,'inner_extraction_single_team_root':True,
    'parameter_inference_command':cmd,'returncode':run.returncode,'seconds':time.perf_counter()-t0,
    'expert_prediction_shape':[181,322],'IDs_exact_order':True,'finite_positive':True,
    'pdf_review':report,'README_sha256':sha(outer['AIC-2026-53177580-README.md']),
    'external_delivery_not_verified':['platform highest-result identity','drive access/submission'],
    'scope':'Only independent parameter inference; no training or original staging/archive changes. Python audit guard, not OS isolation.',
    'created_utc':datetime.now(timezone.utc).isoformat()}
(ROOT/'evidence'/'INDEPENDENT_NESTED_REVIEW.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n','utf-8')
print(json.dumps({k:receipt[k] for k in ('passed','fresh_parameter_inference_passed','main_archive_sha256','no_word_or_tex_recursive','csv_sha256','fresh_audit_root','seconds')},ensure_ascii=False,indent=2))
