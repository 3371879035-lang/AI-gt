import csv
import hashlib
import io
import json
import math
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

HOME = Path(__file__).resolve().parent / 'spout1_pool141_no_alignment_v1'
sha = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
freeze = json.loads((HOME / 'FREEZE.json').read_text(encoding='utf-8'))
assert sha(HOME / 'FREEZE.json') == 'e9e75dcf5b8832a49c06e9d3f2d7bf640eb3ea2a57b539fe69c391e26372c1ce'
for item in (freeze['recipe'], freeze['decoder']):
    assert sha(item['path']) == item['sha256']
recipe = json.loads((HOME / 'RECIPE.json').read_text(encoding='utf-8'))
for item in recipe['inputs']:
    assert sha(HOME / item['file']) == item['sha256']
for item in recipe['members']:
    assert sha(HOME / item['file']) == item['sha256']
name = '求放过_SP1_POOL141_bf_tap_predict_round2.zip'
paths = [HOME / f'independent_{i}' / name for i in (1, 2)]
assert paths[0].read_bytes() == paths[1].read_bytes()
assert (paths[0].parent / 'result.csv').read_bytes() == (paths[1].parent / 'result.csv').read_bytes()

def read_zip(path):
    with zipfile.ZipFile(path) as archive:
        assert archive.namelist() == ['result.csv']
        assert archive.testzip() is None
        raw = archive.read('result.csv')
    return raw, list(csv.reader(io.StringIO(raw.decode('utf-8-sig'))))

new_raw, new = read_zip(paths[0])
_, parent = read_zip(HOME / 'inputs/E235.zip')
with (HOME / 'inputs/test_samples.csv').open(encoding='utf-8-sig', newline='') as handle:
    meta = list(csv.DictReader(handle))
assert new[0] == parent[0]
assert len(new) == len(parent) == len(meta) + 1 == 323
ids = [r[0] for r in new[1:]]
assert ids == [r[0] for r in parent[1:]] == [r['sample_id'] for r in meta]
assert len(set(ids)) == 322
counts = Counter(r['spout_no'] for r in meta)
assert counts == {'1': 164, '2': 158}
iron_preserved = spout2_preserved = spout1_changed = 0
changes = []
for current, old, sample in zip(new[1:], parent[1:], meta):
    assert len(current) == len(old) == 3
    assert current[0] == old[0]
    assert current[1] == old[1]
    iron_preserved += 1
    assert all(math.isfinite(float(v)) and float(v) > 0 for v in current[1:])
    if sample['spout_no'] == '2':
        assert current[2] == old[2]
        spout2_preserved += 1
    else:
        assert current[2] != old[2]
        spout1_changed += 1
        changes.append(float(current[2]) - float(old[2]))
assert (iron_preserved, spout2_preserved, spout1_changed) == (322, 158, 164)
report = {
    'schema': 'root_fixed_spout1_diagnostic_artifact_qa_v1',
    'at_utc': datetime.now(timezone.utc).isoformat(),
    'status': 'artifact_and_cached_function_reproduction_passed_source_admission_pending',
    'freeze_sha256': sha(HOME / 'FREEZE.json'),
    'recipe_sha256': sha(HOME / 'RECIPE.json'),
    'decoder_sha256': sha(HOME / 'decode_fixed_route.py'),
    'source_members': len(recipe['members']),
    'row_count': 322,
    'unique_ordered_ids_exact_current_release': True,
    'test_csv_sha256': sha(HOME / 'inputs/test_samples.csv'),
    'zip_only_result_csv': True,
    'finite_positive': True,
    'Iron_literal_E235_exact_rows': iron_preserved,
    'spout2_Time_literal_E235_exact_rows': spout2_preserved,
    'spout1_Time_changed_rows': spout1_changed,
    'spout1_mean_prediction_change_seconds': sum(changes) / len(changes),
    'allrows_mean_prediction_change_seconds': sum(changes) / 322,
    'independent_fresh_process_cached_decode_count': 2,
    'independent_CSV_and_ZIP_bytes_exact': True,
    'outputs': [dict(path=str(path), zip_sha256=sha(path), csv_sha256=hashlib.sha256(new_raw).hexdigest(), bytes=path.stat().st_size) for path in paths],
    'official_score_known': False,
    'official_upload_performed': False,
    'new_training_updates': 0,
    'saved_model_inference_calls': 0,
    'model_training_and_saved_weight_replay_fully_accepted': False,
    'limitations': freeze['limitations'],
}
target = HOME / 'ROOT_ARTIFACT_QA.json'
assert not target.exists()
target.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
print(json.dumps({'path': str(target), 'sha256': sha(target), **{k: report[k] for k in ('status', 'source_members', 'Iron_literal_E235_exact_rows', 'spout2_Time_literal_E235_exact_rows', 'spout1_Time_changed_rows', 'allrows_mean_prediction_change_seconds', 'outputs')}}, ensure_ascii=False))
