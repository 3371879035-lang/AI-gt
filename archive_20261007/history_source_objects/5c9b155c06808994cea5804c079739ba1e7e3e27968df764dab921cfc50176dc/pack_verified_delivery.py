"""Package complete materials and disjoint parameter/source helper archives."""
import csv
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parent
STAGE = ROOT / 'staging' / 'AIC-2026-53177580-求放过-复赛-张一涵'
TEAM = STAGE.name
MODEL_DIR = 'AIC-2026-53177580-模型文件与运行环境'
CODE_DIR = 'AIC-2026-53177580-算法代码'
EXPECTED = 'bab16175ba0dc8e921c55b65537e17e66aaf0c144f77b51f935f4cab51c0eb28'
EXPECTED_INNER = 'a0ce055e2491d85ee1b7bc9029e36401bda9f284b4ee566b9a651da2c1deca1c'

def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def manifest_tree(path):
    return {p.relative_to(path).as_posix(): digest(p) for p in path.rglob('*') if p.is_file()}

state = json.loads((ROOT/'evidence'/'EXPORT_STATUS.json').read_text('utf-8'))
assert state.get('success') and state.get('all_181_loaded_predictions_exact')
assert state['direct_parameters_csv_sha256'] == EXPECTED
before = json.loads((ROOT/'evidence'/'BEFORE_MANIFEST.json').read_text('utf-8'))
after = manifest_tree(STAGE)
original_parameters = [n for n in before if Path(n).suffix.lower() in ('.pt', '.joblib')]
assert len(original_parameters) == 48
assert all(after.get(n) == before[n] for n in original_parameters)
parameters = [n for n in after if Path(n).suffix.lower() in ('.pt', '.joblib')]
assert len(parameters) == 229
weights = STAGE/MODEL_DIR/'time'/'weights'
mf = json.loads((weights/'MODEL_MANIFEST.json').read_text('utf-8'))
assert mf['complete_181'] and mf['member_count'] == len(mf['entries']) == 181
assert len(list(weights.glob('*.pt'))) == 181
for e in mf['entries']:
    assert digest(weights/e['checkpoint']) == e['sha256']

result_dir = STAGE/'AIC-2026-53177580-赛题结果文档'
csv_paths = list(result_dir.glob('*.csv'))
zip_paths = list(result_dir.glob('*.zip'))
assert len(csv_paths) == len(zip_paths) == 1
assert digest(csv_paths[0]) == EXPECTED and digest(zip_paths[0]) == EXPECTED_INNER
with zipfile.ZipFile(zip_paths[0]) as z:
    assert z.testzip() is None and z.namelist() == ['result.csv']
    assert z.read('result.csv') == csv_paths[0].read_bytes()
with csv_paths[0].open(encoding='utf-8-sig', newline='') as f:
    reader = csv.DictReader(f)
    assert reader.fieldnames == ['sample_id', 'pred_tap_iron', 'pred_tap_time_len']
    rows = list(reader)
assert len(rows) == 322 and len({r['sample_id'] for r in rows}) == 322
import math
assert all(math.isfinite(float(r[k])) and float(r[k]) > 0 for r in rows for k in ('pred_tap_iron','pred_tap_time_len'))
with (ROOT/'data'/'test_samples.csv').open(encoding='utf-8-sig', newline='') as f:
    assert [r['sample_id'] for r in csv.DictReader(f)] == [r['sample_id'] for r in rows]

assert not any('__pycache__' in n or Path(n).suffix.lower() in ('.pyc','.aux','.log','.tmp') for n in after)
expected_new = set(after)-set(before)
assert len(expected_new) == 183  # 181 weights + manifest + loader
expected_new_without_weights = {n for n in expected_new if not n.startswith(MODEL_DIR+'/time/weights/')}
assert expected_new_without_weights == {CODE_DIR+'/time_pipeline/重训专家/predict_all_experts.py'}
assert len(after) == 375

def is_parameter_item(name):
    p = Path(name)
    if p.suffix.lower() in ('.pt','.joblib'):
        return True
    # Required parameter identity/loading manifests and learned/configured state.
    if name.startswith(MODEL_DIR+'/time/weights/') or name.startswith(MODEL_DIR+'/iron/'):
        return True
    if p.name in ('MODEL_MANIFEST.json', 'E235_ARTIFACT_MANIFEST.json', 'ARTIFACT_MANIFEST.json', 'FROZEN_SELECTION.json'):
        return True
    if p.name == 'expert_keys.json':
        return True
    if '/models/' in name and p.suffix.lower() == '.json':
        return True
    return False

shared_tree = {n for n in after if n.startswith(CODE_DIR+'/') or n.startswith(MODEL_DIR+'/')}
parameter_set = {n for n in shared_tree if is_parameter_item(n)}
source_set = shared_tree-parameter_set
assert not parameter_set & source_set and parameter_set | source_set == shared_tree
assert all(n in parameter_set for n in parameters)
assert not any(Path(n).suffix.lower() in ('.pt','.joblib') for n in source_set)
assert not any(Path(n).suffix.lower() == '.py' for n in parameter_set)

archives = [
    ('AIC-2026-53177580-求放过-复赛-作品材料.zip', set(after)),
    ('AIC-2026-53177580-训练好的模型参数文件.zip', parameter_set),
    ('AIC-2026-53177580-可复现训练脚本及推理代码.zip', source_set),
]
receipts = []
for name, names in archives:
    out = ROOT/name
    with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for rel in sorted(names):
            item = zipfile.ZipInfo(TEAM+'/'+rel, (2026,10,7,20,0,0))
            item.compress_type = zipfile.ZIP_DEFLATED
            item.external_attr = 0o100644 << 16
            z.writestr(item, (STAGE/rel).read_bytes(), compresslevel=6)
    with zipfile.ZipFile(out) as z:
        assert z.testzip() is None
        assert len(z.namelist()) == len(names)
        for rel in names:
            assert hashlib.sha256(z.read(TEAM+'/'+rel)).hexdigest() == after[rel]
    receipts.append({'file':name,'sha256':digest(out),'bytes':out.stat().st_size,'file_count':len(names)})

receipt = {'all_original_48_parameter_hashes_unchanged':True,'new_final_time_parameter_count':181,
           'total_parameter_or_preprocessor_files':229,'main_files':len(after),
           'csv_sha256':EXPECTED,'inner_result_zip_sha256':EXPECTED_INNER,
           'split_archives_disjoint':True,'split_union_equals_code_models_tree':True,
           'split_parameter_files':sorted(parameter_set),'split_source_files':sorted(source_set),
           'archives':receipts}
(ROOT/'evidence'/'FINAL_DELIVERY_MANIFEST.json').write_text(json.dumps(after,ensure_ascii=False,indent=2),'utf-8')
(ROOT/'evidence'/'VERIFIED_ARCHIVES.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),'utf-8')
print(json.dumps({k:v for k,v in receipt.items() if not k.startswith('split_')},ensure_ascii=False,indent=2))
