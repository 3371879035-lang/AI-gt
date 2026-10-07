"""Root read-only artifact verification; no optimizer, model inference, or remote access."""
from pathlib import Path
import csv
import datetime
import hashlib
import io
import json
import math
import zipfile
import numpy as np

BASE = Path(__file__).resolve().parent
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def table(raw):
    rows = list(csv.reader(io.StringIO(raw.decode('utf-8-sig'))))
    assert rows[0] == ['sample_id', 'pred_tap_iron', 'pred_tap_time_len']
    assert len(rows) == 323 and all(len(r) == 3 for r in rows)
    return rows[1:]

freeze = read(BASE / 'FULLFIT_FREEZE.json')
freeze_sha = sha(BASE / 'FULLFIT_FREEZE.json')
ready = read(BASE / 'READY_DIAGNOSTIC.json')
result_path = BASE / 'fullfit_artifacts' / 'RESULT.json'
result = read(result_path)
assert ready['ready'] and ready['source_freeze_sha256'] == freeze_sha
assert result['source_freeze_sha256'] == freeze_sha
assert result['status'] == 'complete' and result['FIT_rows'] == 2754 and result['query_rows'] == 322
assert result['completed_steps'] == result['AdamW_steps_this_process'] == result['backward_calls_this_process'] == 2000
assert result['test_targets_read'] is False and result['test_metrics_computed'] is False
assert result['official_score'] is None
for rel, expected in freeze['source_hashes'].items():
    assert sha(BASE / 'capsule' / rel) == expected
    assert sha(BASE / rel) == expected
assert result['source_hashes'] == freeze['source_hashes']
for rel, expected in freeze['export_source_hashes'].items():
    assert sha(BASE / rel) == expected
assert sha(BASE / 'capsule' / 'input_packet.pt') == freeze['packet_sha256'] == result['packet_sha256']
assert sha(BASE / 'capsule' / 'CAPSULE.json') == freeze['capsule_manifest_sha256']
for key in ['data_manifest', 'release_identity_review', 'test_features', 'pre_feedback_scientific_question', 'packet_and_recipe_gate']:
    binding = freeze[key]
    assert sha(binding['path']) == binding['sha256']
for key in ['csv', 'zip', 'canonical_Iron_comparison', 'user_reported_official_receipt']:
    binding = freeze['baseline'][key]
    assert sha(binding['path']) == binding['sha256']
selected = next(r for r in result['checkpoint_records'] if r['step'] == 2000)
checkpoint = BASE / 'fullfit_artifacts' / 'step_02000.pt'
prediction_path = BASE / 'fullfit_artifacts' / 'step_02000_prediction.npz'
assert sha(checkpoint) == selected['checkpoint_sha256']
assert sha(prediction_path) == selected['prediction_sha256']
audits = []
for number in [1, 2]:
    p = BASE / 'fullfit_artifacts' / f'decoder_{number}_AUDIT.json'
    a = read(p)
    assert a['passed'] and a['fresh_decoder_byteexact'] and a['training_state_unchanged']
    assert a['actual_AdamW_updates'] == a['actual_backward_calls'] == 0
    assert a['test_targets_read'] is False
    assert a['source_hashes'] == freeze['source_hashes']
    assert a['source_freeze_sha256'] == freeze_sha and a['result_sha256'] == sha(result_path)
    for key in ['checkpoint_sha256', 'complete_state_sha256', 'prediction_sha256', 'prediction_array_sha256']:
        assert a[key] == selected[key]
    audits.append((p, a))
assert audits[0][1]['identity']['pid'] != audits[1][1]['identity']['pid']
assert audits[0][1]['identity']['create_time'] != audits[1][1]['identity']['create_time']
baseline_raw = Path(freeze['baseline']['csv']['path']).read_bytes()
baseline_rows = table(baseline_raw)
packages = []
receipts = []
for folder in ['package', 'fresh_verification']:
    zp = BASE / folder / '求放过_bf_tap_predict_round2.zip'
    raw = (BASE / folder / 'result.csv').read_bytes()
    receipt = read(BASE / folder / 'INFERENCE_RECEIPT.json')
    with zipfile.ZipFile(zp) as z:
        assert z.namelist() == ['result.csv'] and z.testzip() is None
        assert z.read('result.csv') == raw
    assert sha(zp) == receipt['zip_sha256'] == ready['zip_sha256']
    assert hashlib.sha256(raw).hexdigest() == receipt['csv_sha256'] == ready['result_sha256']
    assert receipt['fresh_decoder_audit_sha256'] == [sha(p) for p, _ in audits]
    assert receipt['source_freeze_sha256'] == freeze_sha
    assert receipt['fullfit_result_sha256'] == sha(result_path)
    assert receipt['checkpoint_sha256'] == sha(checkpoint)
    assert receipt['model_prediction_sha256'] == sha(prediction_path)
    assert receipt['test_rows'] == 322 and receipt['test_targets_read'] is False
    assert receipt['E235_predictions_used_as_training_supervision'] is False
    assert receipt['automatic_competition_upload'] is False and receipt['official_score'] is None
    packages.append((zp, raw, table(raw)))
    receipts.append(receipt)
assert packages[0][0].read_bytes() == packages[1][0].read_bytes()
assert packages[0][1] == packages[1][1] and receipts[0]['process_id'] != receipts[1]['process_id']
rows = packages[0][2]
ids = [r[0] for r in rows]
assert len(set(ids)) == 322 and ids == [r[0] for r in baseline_rows]
assert hashlib.sha256('\n'.join(ids).encode()).hexdigest() == freeze['ordered_test_ids_sha256']
with np.load(prediction_path, allow_pickle=False) as a:
    assert set(a.files) == {'query_ids', 'prediction'}
    assert a['query_ids'].astype(str).tolist() == ids and a['prediction'].shape == (322, 2)
    assert [r[2] for r in rows] == [format(float(x), '.10f') for x in a['prediction'][:, 1]]
assert [r[1] for r in rows] == [r[1] for r in baseline_rows]
assert all(r[2] != b[2] for r, b in zip(rows, baseline_rows))
assert all(math.isfinite(float(x)) and float(x) > 0 for r in rows for x in r[1:])
assert packages[0][1] != baseline_raw
assert sha(packages[0][0]) != freeze['baseline']['zip']['sha256']
report = {
    'schema': 'root_diagnostic_ready_review_v1',
    'completed_at_UTC': datetime.datetime.now(datetime.timezone.utc).isoformat(),
    'passed': True, 'scope': 'independent root local bytes, provenance, saved-audit receipts and exact export verification',
    'zip_path': str(packages[0][0]), 'zip_sha256': sha(packages[0][0]),
    'zip_bytes': packages[0][0].stat().st_size, 'result_sha256': ready['result_sha256'],
    'source_freeze_sha256': freeze_sha, 'fullfit_result_sha256': sha(result_path),
    'actual_fullfit_updates': 2000, 'model_source_and_packet_hashes_exact': True,
    'two_fresh_GPU_saved_decoder_receipts_valid': True,
    'two_fresh_export_processes_CSV_ZIP_byteexact': True,
    'ZIP_only_result_csv_CRC_valid': True, 'test_rows': 322,
    'unique_ids_order_exact': True, 'fixed_E235_Iron_text_exact': True,
    'new_Time_equals_saved_model_prediction_10dp': True, 'changed_Time_rows': 322,
    'positive_finite_predictions': True, 'official_score': None,
    'classification': 'diagnostic_only_local_negative_not_promotion',
    'root_additional_training_updates': 0, 'root_additional_model_inferences': 0,
    'root_remote_calls': 0, 'automatic_competition_upload': False,
    'limitations': ['single official aggregate cannot identify unique root cause',
                    'entire E235 model source not reconstructed',
                    'saved decoder verification is not repeated full training',
                    'not a cross-platform byteexact claim']
}
out = BASE / 'ROOT_DIAGNOSTIC_READY_REVIEW.json'
with out.open('x', encoding='utf-8') as f:
    json.dump(report, f, ensure_ascii=False, indent=2)
    f.write('\n')
print(json.dumps({'passed': True, 'review': str(out), 'review_sha256': sha(out), 'ZIP': report['zip_path'], 'ZIP_sha256': report['zip_sha256'], 'ZIP_bytes': report['zip_bytes']}, ensure_ascii=False))
