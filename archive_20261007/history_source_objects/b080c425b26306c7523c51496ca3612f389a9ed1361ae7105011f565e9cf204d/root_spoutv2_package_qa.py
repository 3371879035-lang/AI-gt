"""Read one user-authorized revised ZIP, preserve bytes, and check release metadata.
No third-party script is imported or executed. No model/label/optimizer is used.
"""
import csv
import hashlib
import io
import json
import math
import shutil
import zipfile
from pathlib import Path

BASE = Path(r'D:\AI+钢铁\research\deepseek_five_audit_20261002\e235_artifact\independent_1\求放过_bf_tap_predict_round2.zip')
SOURCE = Path(r'D:\AI+钢铁1\求放过_RETRAINPOOL_SPOUTv2_bf_tap_predict_round2.zip')
OUT = Path(r'D:\AI+钢铁\research\gpu_breakthrough_20261003\submission_spoutv2_diagnostic_20261003')
EXPECTED = 'abb85982cadbbc714fc8d281c0d96eff0e6f8286943984c8befd8c602c1f6b0d'

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def readzip(p):
    with zipfile.ZipFile(p) as z:
        assert z.namelist() == ['result.csv']
        assert z.testzip() is None
        blob = z.read('result.csv')
    return blob, list(csv.reader(io.StringIO(blob.decode('utf-8-sig'))))

assert sha(SOURCE) == EXPECTED
assert sha(BASE) == '010e0e6acd4cf612dd646fa9c77d6196f9af3f22444b02a343c8891a15cd4d7a'
data, rows = readzip(SOURCE)
base_data, base_rows = readzip(BASE)
assert len(rows) == 323 and rows[0] == base_rows[0]
assert len({r[0] for r in rows[1:]}) == 322
assert [r[0] for r in rows[1:]] == [r[0] for r in base_rows[1:]]
assert [r[1] for r in rows[1:]] == [r[1] for r in base_rows[1:]]
assert all(len(r) == 3 and all(math.isfinite(float(r[i])) and float(r[i]) > 0 for i in (1, 2)) for r in rows[1:])
with Path(r'D:\AI+钢铁\复赛_test\test_samples(1).csv').open(encoding='utf-8-sig', newline='') as f:
    meta = list(csv.DictReader(f))
assert [r['sample_id'] for r in meta] == [r[0] for r in rows[1:]]
deltas = [float(r[2]) - float(b[2]) for r, b in zip(rows[1:], base_rows[1:])]
groups = {}
for group in sorted({r['spout_no'] for r in meta}):
    values = [d for m, d in zip(meta, deltas) if m['spout_no'] == group]
    mean = math.fsum(values) / len(values)
    groups[group] = {'count': len(values), 'changed_time_rows': sum(d != 0 for d in values),
                     'time_mean_difference_vs_E235': mean,
                     'time_difference_min': min(values), 'time_difference_max': max(values),
                     'time_difference_std': math.sqrt(math.fsum((d-mean)**2 for d in values)/len(values))}
OUT.mkdir(exist_ok=False)
(OUT / 'package').mkdir()
copy = OUT / 'package' / SOURCE.name
shutil.copyfile(SOURCE, copy)
assert sha(copy) == EXPECTED
report = {'schema': 'root_revised_SPOUTv2_artifact_QA_v1', 'passed': True,
          'status': 'artifact_verified_candidate_source_and_information_admission_pending',
          'source_path': str(SOURCE), 'local_candidate_copy': str(copy),
          'zip_sha256': EXPECTED, 'csv_sha256': hashlib.sha256(data).hexdigest(),
          'zip_bytes': copy.stat().st_size, 'only_result_csv': True, 'rows': 322,
          'ordered_ids_equal_E235_and_current_release': True, 'iron_strings_exact_E235': True,
          'all_prediction_values_positive_finite': True, 'test_release': 'synthetic_round2_v2',
          'spout_group_aggregate_differences_vs_E235': groups,
          'time_mean_difference_vs_E235': math.fsum(deltas)/322,
          'time_RMS_difference_vs_E235': math.sqrt(math.fsum(d*d for d in deltas)/322),
          'official_score': None, 'official_uploaded': False,
          'third_party_code_executed': False, 'test_truth_read': False,
          'history_prediction_as_supervision': False, 'new_training_updates': 0}
path = OUT / 'ROOT_ARTIFACT_QA.json'
with path.open('x', encoding='utf-8', newline='\n') as f:
    f.write(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
print(json.dumps({'report': {'path': str(path), 'sha256': sha(path)}, 'candidate': str(copy),
                  'zip_sha256': EXPECTED, 'csv_sha256': report['csv_sha256'], 'groups': groups}, ensure_ascii=False))
