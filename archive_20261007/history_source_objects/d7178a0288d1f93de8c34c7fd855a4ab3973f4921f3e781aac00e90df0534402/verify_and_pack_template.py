"""Validate adapted delivery, then verify a fresh extraction before publication."""
from pathlib import Path
import csv, hashlib, io, json, math, os, subprocess, time, zipfile

ROOT = Path(__file__).resolve().parent
NAME = 'AIC-2026-53177580-求放过-复赛-张一涵'
STAGE = ROOT / 'staging' / NAME
PREFIX = 'AIC-2026-53177580-'
CSV_SHA = 'bab16175ba0dc8e921c55b65537e17e66aaf0c144f77b51f935f4cab51c0eb28'
RESULT_SHA = 'a0ce055e2491d85ee1b7bc9029e36401bda9f284b4ee566b9a651da2c1deca1c'
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))
def save(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')

status = read(ROOT / 'evidence/runtime_status.json')
assert status.get('finished'), 'Training runner has not completed'
assert len(status['runs']) == 3
assert all(r['returncode'] == 0 and r['initially_absent'] for r in status['runs'])
experts = read(ROOT / 'full_work/experts/RETRAIN_REPORT.json')
assert experts['total'] == experts['finished'] == experts['identical'] == 181
assert experts['all_identical'] and experts['max_abs_diff_overall'] == 0
for mode in ['frozen', 'full']:
    assert sha(ROOT / (mode+'_work') / 'result.csv') == CSV_SHA
refit = read(ROOT/'full_work/e235_train/research/user_requested_E235/MODEL_REPRODUCTION/evidence/FULL_REFIT.json')
assert refit['settings']['epochs'] == 11 and refit['settings']['experts'] == 13
assert [row['epoch'] for row in refit['curves']] == list(range(12))
def csv_column(path, index):
    return [float(row[index]) for row in list(csv.reader(Path(path).open(encoding='utf-8-sig')))[1:]]
model_root=STAGE/(PREFIX+'模型文件与运行环境')
iron_reference=[float(x) for x in (model_root/'inputs/e235_iron.txt').read_text('utf-8').split()]
assert csv_column(ROOT/'full_work/cold_iron/result.csv',1) == iron_reference
assert csv_column(ROOT/'full_work/e235/result.csv',2) == csv_column(model_root/'time/e235_time_package_result.csv',2)
testlog = (ROOT / 'logs/tests_run.log').read_text(encoding='utf-8')
assert '13 passed' in testlog and '2 skipped' in testlog
report = read(ROOT / 'report_work/final_report_verification.json')
contract = read(ROOT / 'requirements_final_review.json')
assert contract['hard_missing_items'] == [] and contract['conclusion'].startswith('PASS_')
assert contract['technical_report']['team_only_names_and_roles_no_division_or_solo_claim']
assert contract['technical_report']['pdf_sha256'] == report['pdf_sha256']
assert contract['stage_file_count_readonly_review'] == 192
assert report['body_han_chars_excluding_title_cover'] >= 3000
assert report['pdf_all_paragraphs_and_tablecells_present']
assert report['no_individual_work_attribution']
assert sha(STAGE/(PREFIX+'技术方案.docx')) == report['docx_sha256']
assert sha(STAGE/(PREFIX+'技术方案.pdf')) == report['pdf_sha256']
assert report['visual_inspection']['no_clipping_overlap_missing_glyphs']

before = read(ROOT / 'before_manifest.json')
mapping = read(ROOT / 'directory_migration.json')['directory_mapping']
def moved(name):
    if name == PREFIX+'requirements.txt':
        return PREFIX+'模型文件与运行环境/'+name
    first, sep, tail = name.partition('/')
    return mapping.get(first, first)+sep+tail
current = {p.relative_to(STAGE).as_posix(): sha(p) for p in STAGE.rglob('*') if p.is_file()}
tex_name=PREFIX+'技术方案.tex'
assert set(current) == {moved(k) for k in before} | {tex_name}, 'Added or missing material files'
assert len(current) == 192
latex=read(ROOT/'report_work/latex_report_verification.json')
assert latex['passed'] and sha(STAGE/tex_name) == latex['tex_sha256']
assert sha(STAGE/(PREFIX+'技术方案.pdf')) == latex['pdf_sha256']
params = [k for k in before if Path(k).suffix in ['.pt','.joblib']]
assert len(params) == 48
assert all(current[moved(k)] == before[k] for k in params)
assert read(ROOT / 'source_path_only_changes.json')['passed']
identity=read(ROOT/'evidence/SOURCE_IDENTITY_FINAL.json')
assert all(identity['checks'].values())
changed = [{'before': k, 'after': moved(k)} for k,v in before.items() if current[moved(k)] != v]
allowed_changes = {PREFIX+'README.md', PREFIX+'技术方案.docx', PREFIX+'技术方案.pdf',
    PREFIX+'算法代码/e235_warm_expert_train/README_训练说明.md'}
allowed_changes.update(x['file'] for x in read(ROOT/'source_path_only_changes.json')['changed_python_files'])
assert all(x['after'] in allowed_changes for x in changed)

results = STAGE / (PREFIX+'赛题结果文档')
assert sha(results/'result.csv') == CSV_SHA
result_zip = results / '求放过_bf_tap_predict_round2.zip'
assert sha(result_zip) == RESULT_SHA
with zipfile.ZipFile(result_zip) as z:
    assert z.namelist() == ['result.csv'] and z.testzip() is None
    assert hashlib.sha256(z.read('result.csv')).hexdigest() == CSV_SHA
rows = list(csv.reader(io.StringIO((results/'result.csv').read_text('utf-8-sig'))))
assert rows[0] == ['sample_id','pred_tap_iron','pred_tap_time_len']
assert len(rows)-1 == 322 and len({r[0] for r in rows[1:]}) == 322
assert all(len(r)==3 and all(math.isfinite(float(v)) and float(v)>0 for v in r[1:]) for r in rows[1:])
ids = read(STAGE/(PREFIX+'模型文件与运行环境/inputs/sample_ids.json'))
assert [r[0] for r in rows[1:]] == [str(x) for x in ids]

archive = ROOT / 'AIC-2026-53177580-求放过-复赛-作品材料.zip'
assert not archive.exists(), 'Refusing to overwrite a previous verification archive'
with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
    for name in sorted(current):
        z.write(STAGE/name, NAME+'/'+name)
extract = ROOT / 'final_archive_check'
assert not extract.exists()
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None and len(z.infolist()) == 192
    for info in z.infolist():
        path=Path(info.filename)
        assert not path.is_absolute() and '..' not in path.parts
        assert path.parts[0] == NAME
    z.extractall(extract)
package = extract / NAME
actual = {p.relative_to(package).as_posix():sha(p) for p in package.rglob('*') if p.is_file()}
assert actual == current
config = read(ROOT/'paths.json')
env = dict(os.environ)
env.update(PYTHONUTF8='1',PYTHONIOENCODING='utf-8',PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1',
    PYTHONPATH=str(ROOT/'guard'),COLD_AUDIT_ROOT=str(ROOT),
    AUDIT_VENV=str(Path(config['python']).parent.parent),
    OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
code=package/(PREFIX+'算法代码')
work=ROOT/'final_archive_frozen_work'
assert not work.exists()
command=[config['python'],'-X','utf8','-B',str(code/'reproduce_end_to_end.py'),
    '--data-dir',str(ROOT/'data'),'--mode','frozen','--work',str(work),'--workers','1']
started=time.time()
run=subprocess.run(command,cwd=code,env=env,capture_output=True,text=True,encoding='utf-8',errors='replace')
(ROOT/'logs/final_archive_frozen_run.log').write_text(run.stdout+'\n'+run.stderr,encoding='utf-8')
assert run.returncode == 0, run.stdout+'\n'+run.stderr
assert sha(work/'result.csv') == CSV_SHA
events=[json.loads(line) for line in (ROOT/'evidence/isolation_events.jsonl').read_text('utf-8').splitlines() if line.strip()]
denied=[x for x in events if x['event'] in ['denied_external_open','denied_network']]
assert not denied, denied
receipt={
    'passed': True, 'candidate_archive':str(archive),'archive_sha256':sha(archive),'archive_bytes':archive.stat().st_size,
    'material_file_count':len(current),'unchanged_model_parameter_files':len(params),
    'changed_files':changed,'unchanged_result_csv_sha256':CSV_SHA,'unchanged_result_zip_sha256':RESULT_SHA,
    'result_samples':322,'full_retrain_seconds':status['runs'][1]['seconds'],
    'time_experts_retrained':181,'time_experts_exact_matches':181,'iron_and_e235_max_delta':0,
    'pytest':'13 passed, 2 skipped','report_body_han_chars':report['body_han_chars_excluding_title_cover'],
    'report_pdf_pages':report['pdf_pages'],'report_docx_sha256':report['docx_sha256'],'report_pdf_sha256':report['pdf_sha256'],
    'report_latex_source_sha256':latex['tex_sha256'],'report_pdf_compiled_from_latex':True,
    'team_names_and_roles_only':True,'archive_fresh_extraction_files_equal':True,
    'archive_frozen_inference_command':command,'archive_frozen_inference_seconds':time.time()-started,
    'no_denied_external_model_reads_or_network':True,
    'environment_scope':'Reuse separately verified clean CPU venv; new training directories. Python audit hook only, not OS isolation.',
    'training_scope':'Iron and 181 time experts cold-trained; E235 fixed 11-epoch warm refit from bundled own-trained initializers.',
    'official_account_best_score_live_verified':False,
}
save(ROOT/'evidence/FINAL_TEMPLATE_PACKAGE_RECEIPT.json',receipt)
save(ROOT/'evidence/final_material_manifest.json',current)
print(json.dumps({k:receipt[k] for k in ['passed','archive_sha256','archive_bytes','material_file_count','unchanged_model_parameter_files','full_retrain_seconds','report_body_han_chars','archive_frozen_inference_seconds']},ensure_ascii=False,indent=2))
