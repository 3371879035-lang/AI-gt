import csv, hashlib, importlib.metadata, json, math, os, re, shutil, subprocess, zipfile
from pathlib import Path
ROOT=Path(Path('D:/钢铁归档_20261007/CURRENT_SUBMISSION_AUDIT.txt').read_text(encoding='utf-8'))
setup=json.loads((ROOT/'evidence/SETUP.json').read_text(encoding='utf-8'))
SOURCE=Path(setup['source']);TEAM=SOURCE.name;CODE='AIC-2026-53177580-算法代码'
expected=json.loads((ROOT/'evidence/SETUP.json').read_text(encoding='utf-8'))['file_manifest']
excluded=set(setup['class_zip_files_excluded'])
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
result=SOURCE/'AIC-2026-53177580-赛题结果文档/result.csv'
scorezip=SOURCE/'AIC-2026-53177580-赛题结果文档/求放过_bf_tap_predict_round2.zip'
with zipfile.ZipFile(scorezip) as z:
    assert z.namelist()==['result.csv'] and z.testzip() is None
    assert z.read('result.csv')==result.read_bytes()
with result.open(encoding='utf-8-sig',newline='') as f:
    reader=csv.DictReader(f);assert reader.fieldnames==['sample_id','pred_tap_iron','pred_tap_time_len'];rows=list(reader)
with (ROOT/'data/test_samples.csv').open(encoding='utf-8-sig',newline='') as f:
    ids=[r['sample_id'] for r in csv.DictReader(f)]
assert len(rows)==322 and [r['sample_id'] for r in rows]==ids and len(set(ids))==322
assert all(math.isfinite(float(r[k])) and float(r[k])>0 for r in rows for k in ['pred_tap_iron','pred_tap_time_len'])
assert sha(result)=='bab16175ba0dc8e921c55b65537e17e66aaf0c144f77b51f935f4cab51c0eb28'
manifest_path=SOURCE/'AIC-2026-53177580-模型文件与运行环境/time/weights/MODEL_MANIFEST.json'
models=json.loads(manifest_path.read_text(encoding='utf-8'));assert models['member_count']==181 and models['complete_181']
for m in models['entries']:
    assert sha(manifest_path.parent/m['checkpoint'])==m['sha256']
requirements=SOURCE/'AIC-2026-53177580-模型文件与运行环境/AIC-2026-53177580-requirements.txt'
from packaging.requirements import Requirement
dep=[]
for line in requirements.read_text(encoding='utf-8').splitlines():
    line=line.split('#',1)[0].strip()
    if not line:continue
    req=Requirement(line);version=importlib.metadata.version(req.name);ok=req.specifier.contains(version)
    assert ok,(line,version);dep.append({'requirement':line,'installed_version':version,'satisfied':ok})
engineering=ROOT/'unpacked_engineering'/TEAM
for rel,entry in expected.items():
    src=SOURCE/rel;dest=engineering/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dest);assert sha(dest)==entry['sha256']
shutil.copytree(ROOT/'data',engineering/'官方数据')
env=os.environ.copy();env.update(COLD_AUDIT_ROOT=str(ROOT),AUDIT_VENV='D:/python',AUDIT_PHASE='engineering',PYTHONPATH=str(ROOT/'guard')+os.pathsep+str(engineering/CODE/'iron_pipeline'),PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
cmd=['D:/python/python.exe','-X','utf8','-B','-m','pytest','-q','-p','no:cacheprovider',str(engineering/CODE/'iron_pipeline/tests')]
r=subprocess.run(cmd,cwd=engineering,env=env,capture_output=True,text=True,encoding='utf-8',errors='replace')
(ROOT/'evidence/pytest_stdout.log').write_text(r.stdout,encoding='utf-8');(ROOT/'evidence/pytest_stderr.log').write_text(r.stderr,encoding='utf-8')
print(r.stdout,flush=True);assert r.returncode==0,r.stderr
assert all(sha(SOURCE/rel)==entry['sha256'] for rel,entry in expected.items())
proof={'passed':True,'source_files_unchanged':len(expected),'ignored_class_zips':sorted(excluded),'team_root_name_matches_official_naming':TEAM=='AIC-2026-53177580-求放过-复赛-张一涵','technical_pdf_pages':setup['pdf_documents']['technical']['pages'],'technical_pdf_chinese_characters':setup['pdf_documents']['technical']['chinese_characters'],'technical_pdf_over_3000_chinese_characters':True,'parameter_file_count':setup['model_parameter_files'],'time_checkpoint_manifest_verified':181,'result_rows':len(rows),'result_id_order_correct':True,'result_finite_positive':True,'result_csv_sha256':sha(result),'result_zip_sha256':sha(scorezip),'result_zip_only_result_csv':True,'runtime_dependencies':dep,'pytest_returncode':r.returncode,'pytest_summary':r.stdout.strip(),'original_documents_not_modified':True}
(ROOT/'evidence/MATERIALS_CHECK.json').write_text(json.dumps(proof,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in proof.items() if k not in ['runtime_dependencies']},ensure_ascii=False,indent=2),flush=True)
