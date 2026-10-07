import argparse, hashlib, json, os, subprocess, time, csv, importlib.metadata
from pathlib import Path
ROOT=Path(Path('D:/钢铁归档_20261007/CURRENT_SUBMISSION_AUDIT.txt').read_text(encoding='utf-8'))
TEAM='AIC-2026-53177580-求放过-复赛-张一涵'
ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['weights','full']);a=ap.parse_args()
branch='parameters' if a.mode=='weights' else 'full'
package=ROOT/('unpacked_'+branch)/TEAM
env=os.environ.copy();env.update(COLD_AUDIT_ROOT=str(ROOT),AUDIT_VENV='D:/python',AUDIT_PHASE=a.mode,PYTHONPATH=str(ROOT/'guard'),PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
cmd=['D:/python/python.exe','-u','-X','utf8','-B',str(package/'AIC-2026-53177580-算法代码/reproduce_end_to_end.py'),'--data-dir',str(ROOT/('test_only_data' if a.mode=='weights' else 'data')),'--mode',a.mode,'--work',str(ROOT/(a.mode+'_output'))]
if a.mode=='full':cmd+=['--workers','12']
evidence=ROOT/'evidence';(evidence/(a.mode+'_command.json')).write_text(json.dumps(cmd,ensure_ascii=False,indent=2),encoding='utf-8')
assert not (ROOT/(a.mode+'_output')).exists()
print('START',a.mode,'without classification ZIP files; output is new',flush=True)
start=time.perf_counter()
with (evidence/(a.mode+'_stdout.log')).open('w',encoding='utf-8') as out,(evidence/(a.mode+'_stderr.log')).open('w',encoding='utf-8') as err:
    r=subprocess.run(cmd,cwd=package,env=env,stdout=out,stderr=err)
result=ROOT/(a.mode+'_output/result.csv')
proof={'mode':a.mode,'returncode':r.returncode,'seconds':time.perf_counter()-start,'result_exists':result.exists(),'classification_zips_present':False,'fresh_work_directory':True,'python_audit_guard_used':True,'isolation_scope':'Python audit hooks, not operating-system/container isolation','runtime_versions':{n:importlib.metadata.version(n) for n in ['numpy','scipy','pandas','scikit-learn','catboost','joblib','torch']}}
if result.exists():
    proof.update(csv_sha256=hashlib.sha256(result.read_bytes()).hexdigest(),rows=len(list(csv.DictReader(result.open(encoding='utf-8-sig')))))
    proof['bytewise_matches_submission']=proof['csv_sha256']=='bab16175ba0dc8e921c55b65537e17e66aaf0c144f77b51f935f4cab51c0eb28'
proof['passed']=r.returncode==0 and proof.get('bytewise_matches_submission') and proof.get('rows')==322
(evidence/(a.mode+'_verification.json')).write_text(json.dumps(proof,ensure_ascii=False,indent=2),encoding='utf-8')
print((evidence/(a.mode+'_stdout.log')).read_text(encoding='utf-8'),flush=True)
if r.returncode:print((evidence/(a.mode+'_stderr.log')).read_text(encoding='utf-8')[-5000:],flush=True)
print(json.dumps(proof,ensure_ascii=False,indent=2),flush=True)
raise SystemExit(0 if proof['passed'] else 1)
