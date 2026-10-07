import csv, hashlib, json, os, shutil, subprocess, time, zipfile
from pathlib import Path

ROOT = Path(r'D:\AI+钢铁5\解压诊断_20261007_211345')
TEAM = 'AIC-2026-53177580-求放过-复赛-张一涵'
CODE = 'AIC-2026-53177580-算法代码'
receipt = json.loads((ROOT/'evidence/DIRECT_DELIVERY_RECEIPT.json').read_text(encoding='utf-8'))
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
native = Path(r'D:\AI+钢铁5\验收_211345')/TEAM
native_manifest = {p.relative_to(native).as_posix():digest(p) for p in native.rglob('*') if p.is_file()}
assert native_manifest == receipt['file_manifest'], 'Native extraction differs from delivery manifest'
fresh = ROOT/'cold_direct'
assert not fresh.exists()
for name in ('unpacked','data','guard','evidence'): (fresh/name).mkdir(parents=True,exist_ok=True)
excluded=[]
with zipfile.ZipFile(receipt['new_zip']) as archive:
    assert archive.testzip() is None
    for item in archive.infolist():
        if item.is_dir(): continue
        p=Path(item.filename)
        if any(part.lower()=='cache' for part in p.parts) or p.suffix.lower() in ('.csv','.npy','.npz','.zip') or p.name=='e235_iron.txt':
            excluded.append(item.filename); continue
        target=fresh/'unpacked'/p
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes(archive.read(item))
for name in ('test_samples.csv','test_features.csv'):
    shutil.copy2(Path(r'D:\AI+钢铁5\双份模型补齐_20261007_2000\data')/name, fresh/'data'/name)
guard = Path(r'D:\AI+钢铁5\双份模型补齐_20261007_2000\guard\sitecustomize.py').read_text(encoding='utf-8')
guard += '''
def _no_training_profile(frame,event,arg):
    if event=='call' and frame.f_code.co_name in {'fit','fit_predict','_stage','read_train','train'} and os.path.normcase(os.path.abspath(frame.f_code.co_filename)).startswith(os.path.join(_root,'unpacked')):
        _record('denied_training_call',frame.f_code.co_filename+':'+frame.f_code.co_name)
        raise RuntimeError('Training not allowed during parameter inference audit')
    return _no_training_profile
sys.setprofile(_no_training_profile)
'''
(fresh/'guard/sitecustomize.py').write_text(guard,encoding='utf-8')
py=Path(r'D:\AI+钢铁5\评审复现_精简包从零_20261007_163655_fa3c5b\venv\Scripts\python.exe')
env=os.environ.copy()
env.update(COLD_AUDIT_ROOT=str(fresh),AUDIT_VENV=str(py.parent.parent),PYTHONPATH=str(fresh/'guard'),PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
cmd=[str(py),'-X','utf8','-B',str(fresh/'unpacked'/TEAM/CODE/'reproduce_end_to_end.py'),'--data-dir',str(fresh/'data'),'--mode','weights','--work',str(fresh/'parameter_output')]
(fresh/'evidence/COMMAND.json').write_text(json.dumps(cmd,ensure_ascii=False,indent=2),encoding='utf-8')
start=time.perf_counter()
r=subprocess.run(cmd,cwd=fresh,env=env,capture_output=True,text=True,encoding='utf-8',errors='replace')
elapsed=time.perf_counter()-start
(fresh/'evidence/stdout.log').write_text(r.stdout,encoding='utf-8')
(fresh/'evidence/stderr.log').write_text(r.stderr,encoding='utf-8')
print(r.stdout,flush=True)
assert r.returncode==0, r.stderr[-3000:]
out=fresh/'parameter_output/result.csv'
assert digest(out)==receipt['original_result_csv_sha256']
rows=list(csv.reader(out.open(encoding='utf-8-sig')))
assert len(rows)==323 and rows[0]==['sample_id','pred_tap_iron','pred_tap_time_len']
events=[json.loads(line) for line in (fresh/'evidence/isolation_events.jsonl').read_text(encoding='utf-8').splitlines()]
assert any(e['event']=='guard_active' for e in events)
denied=[e for e in events if e['event'].startswith('denied_')]
assert not denied, denied
expert_report=json.loads((fresh/'parameter_output/parameter_experts/PREDICT_WEIGHTS_REPORT.json').read_text(encoding='utf-8'))
verification={'passed':True,'native_windows_extraction_verified_files':len(native_manifest),'new_zip_sha256':digest(Path(receipt['new_zip'])),'parameter_inference_seconds':elapsed,'parameter_inference_returncode':r.returncode,'rows':len(rows)-1,'result_csv_sha256':digest(out),'result_bytewise_matches_original':True,'excluded_reference_files':excluded,'training_data_present':False,'audit_guard_active':True,'denied_calls':denied,'expert_report':expert_report,'isolation_scope':'Python audit hooks and training-call profile; not OS/container isolation'}
(ROOT/'evidence/FINAL_DIRECT_VERIFICATION.json').write_text(json.dumps(verification,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in verification.items() if k not in ('excluded_reference_files','expert_report')},ensure_ascii=False,indent=2),flush=True)
