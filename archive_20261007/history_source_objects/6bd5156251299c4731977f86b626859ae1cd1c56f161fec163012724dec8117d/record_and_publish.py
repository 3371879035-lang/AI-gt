"""Attribute user-pasted receipts to exact uploaded artifacts and publish evidence.

No model fitting, parameter changes, test-label inversion or competition upload.
"""
from pathlib import Path
import csv
import hashlib
import io
import json
import math
import os
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
BRANCH = 'codex/five-candidates-20260930'
ANSWER_SHA = 'ef2a5fa946f504b39e952c0d27875e0fd563e0800fdeaa6b85ea1dc82bcc03d7'
INPUTS = [
    ('92e58bfb-91cc-49d7-b005-1bebe4090440', '05_IronK3p5_x_W07bTrainCal_Rebuilt', 0.035062, 0.034684, 96.5127,
     'bdebd71b337b98b037e8162012cd8aaf0674452bcbcea266538bd0f80e16d860'),
    ('2494b5ae-7022-4069-991d-cf35422b97d9', '01_T2W07b_TrainCal_Rebuilt', 0.035057, 0.034684, 96.513,
     'be4d3d4d378241f475f3821e9337057f5f2583f4efa71b0090e32c982f644f45'),
    ('dc1e2532-877f-4531-99a2-0c94d9c433db', '03_narrow_c41_Rebuilt', 0.035057, 0.034809, 96.5067,
     '0dd63b4ce4d7aa613cfe9818400a9765c5e926d532a98f90c7a71e4e485f4833'),
    ('7bf9159a-894d-45f0-8d28-be99e973bc05', '04_IronK3p5_Parameter_Rebuilt', 0.035062, 0.034711, 96.5114,
     'a4ee59412053836100bd06862991870087ea44aff6b1784a61cde332bd16edec'),
]
LABELS = {
    '01_T2W07b_TrainCal_Rebuilt': 'T2W07b 训练期校正版',
    '02_deep_c238_Rebuilt': 'deep_c238 深网络版',
    '03_narrow_c41_Rebuilt': 'narrow_c41 窄深网络版',
    '04_IronK3p5_Parameter_Rebuilt': '铁 k=3.5＋T2 时长',
    '05_IronK3p5_x_W07bTrainCal_Rebuilt': '铁 k=3.5＋W07b 训练期校正时长',
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(Path(path).read_text('utf-8'))


def save(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def git(*args, env=None, input=None):
    return subprocess.run(['git', *args], cwd=REPO, env=env, input=input,
                          text=True, encoding='utf-8', capture_output=True,
                          check=True).stdout.strip()


def record():
    lookup = {}
    for directory in ('five_candidates_20260930', 'five_candidates_20260930_late'):
        for candidate in read(REPO / 'releases' / directory / 'CANDIDATE_INDEX.json')['candidates']:
            lookup.setdefault(candidate['csv_sha256'], []).append(candidate)
    with (REPO / 'research/t2_full_reproduction_20260930/data/test_samples.csv').open(encoding='utf-8-sig', newline='') as stream:
        query_ids = [row['sample_id'] for row in csv.DictReader(stream)]
    records = []
    for prefix, candidate_id, iron, time, score, expected_csv_sha in INPUTS:
        uploaded = Path(r'C:\Users\huani\Downloads') / f'{prefix}_求放过-bf-tap-predict-round2.zip'
        with zipfile.ZipFile(uploaded) as archive:
            assert archive.namelist() == ['result.csv'] and archive.testzip() is None
            data = archive.read('result.csv')
        csv_sha = sha(data)
        zip_sha = sha(uploaded.read_bytes())
        assert csv_sha == expected_csv_sha
        matches = lookup[csv_sha]
        assert {item['candidate'] for item in matches} == {candidate_id}
        assert any(item['zip_sha256'] == zip_sha for item in matches)
        reader = csv.DictReader(io.StringIO(data.decode('utf-8-sig')))
        assert reader.fieldnames == ['sample_id', 'pred_tap_iron', 'pred_tap_time_len']
        rows = list(reader)
        assert len(rows) == 322 and [row['sample_id'] for row in rows] == query_ids
        assert all(math.isfinite(float(row[c])) and float(row[c]) > 0
                   for row in rows for c in ('pred_tap_iron', 'pred_tap_time_len'))
        # Preserve printed platform scores rather than recomputing them from
        # the six-decimal WMAPE fields, which carry rounding uncertainty.
        from_printed_wmape = 100 * (1 - 0.5 * iron - 0.5 * time)
        assert abs(from_printed_wmape - score) < 0.00011
        records.append({
            'candidate': candidate_id, 'label': LABELS[candidate_id],
            'uploaded_file': uploaded.name, 'uploaded_zip_sha256': zip_sha,
            'csv_sha256': csv_sha, 'artifact_identification': 'Both uploaded ZIP and inner CSV exactly match frozen candidate artifacts.',
            'receipt_provenance': 'User-pasted platform receipt, not a live account query.',
            'receipt_to_attachment_association': 'One receipt in preceding message for 92e58bfb; three receipts in latest message paired in the supplied attachment order. Unchanged-target fields agree with these candidate identities.',
            'receipt_recorded_client_date': '2026-10-01',
            'platform_submission_timestamp': None,
            'reported_receipt': {'split': 'synthetic_round2_v2', 'samples': 322,
                                 'wmape_iron': iron, 'wmape_time': time, 'score': score,
                                 'answer_sha256': ANSWER_SHA},
            'score_delta_vs_previous_T2_96p5116': score - 96.5116,
            'score_calculated_from_rounded_wmape_diagnostic_only': from_printed_wmape,
            'answer_sha256_not_used_for_candidate_identity': True,
        })
    assert len({item['csv_sha256'] for item in records}) == 4
    old_deep = read(REPO / 'research/submission_feedback_20260930/DEEP_C238_OFFICIAL_RECEIPT.json')
    deep = {'candidate': old_deep['candidate'], 'label': LABELS[old_deep['candidate']],
            'csv_sha256': old_deep['csv_sha256'],
            'uploaded_file': Path(old_deep['uploaded_zip']).name,
            'uploaded_zip_sha256': old_deep['zip_sha256'],
            'reported_receipt': old_deep['reported_receipt'],
            'receipt_source': 'research/submission_feedback_20260930/DEEP_C238_OFFICIAL_RECEIPT.json',
            'score_delta_vs_previous_T2_96p5116': old_deep['reported_receipt']['score'] - 96.5116}
    all_records = sorted(records + [deep], key=lambda r: r['reported_receipt']['score'], reverse=True)
    save(ROOT / 'MATCHED_OFFICIAL_RECEIPTS.json', {
        'recorded_client_date': '2026-10-01', 'new_uploads_matched': 4,
        'new_receipts': records, 'ranked_five_candidate_receipts': all_records,
        'reported_score_not_local_validation': True,
        'models_training_predictions_unchanged': True,
        'no_labels_or_official_receipts_used_to_fit_models': True,
        'previous_reported_T2': {'score': 96.5116, 'wmape_iron': 0.035057, 'wmape_time': 0.034711},
        'other_candidates_with_no_receipt_received': ['04_huber_c16_Rebuilt', '05_wf10_c66_Rebuilt'],
    })
    best = all_records[0]
    save(ROOT / 'BEST_KNOWN_OFFICIAL_RESULT.json', {
        'recorded_client_date': '2026-10-01', 'scope': 'Best among the user-provided receipts in this project; no live leaderboard query.',
        'candidate': best['candidate'], 'reported_official_score': best['reported_receipt']['score'],
        'reported_receipt': best['reported_receipt'], 'csv_sha256': best['csv_sha256'],
        'uploaded_zip_sha256': best['uploaded_zip_sha256'],
        'score_gain_over_previous_T2': best['reported_receipt']['score'] - 96.5116,
        'model_reproduction_directory': 'releases/five_candidates_20260930/MODEL_REPRODUCTION',
        'parameter_manifest': 'releases/five_candidates_20260930/MODEL_REPRODUCTION/PARAMETER_MANIFEST.json',
        'frozen_T2_parent_and_model_files_not_replaced': True,
        'organiser_compliance_determination': 'Not inferred from a platform score or hash match.',
    })
    # Same two-target additive metric. Check the reported combination for
    # consistency, but never infer sample labels or fit using platform scores.
    by_id = {r['candidate']: r for r in records}
    combo = by_id['05_IronK3p5_x_W07bTrainCal_Rebuilt']['reported_receipt']['score']
    score_iron = by_id['04_IronK3p5_Parameter_Rebuilt']['reported_receipt']['score']
    score_time = by_id['01_T2W07b_TrainCal_Rebuilt']['reported_receipt']['score']
    implied_combo = score_iron + score_time - 96.5116
    save(ROOT / 'FEEDBACK_INTERPRETATION.json', {
        'best_supported_change': 'Training-calibrated W07b Time recipe improves the supplied platform score by 0.0014 over T2.',
        'iron_k3p5_on_this_split': 'Reported Iron WMAPE rises from 0.035057 to 0.035062; score decreases about 0.0002 when Time is unchanged.',
        'combination': {'actual_printed_score': combo, 'sum_of_printed_single_target_scores_minus_T2': implied_combo,
                        'difference': combo - implied_combo, 'consistent_with_printed_rounding': abs(combo - implied_combo) < 0.00021},
        'failed_recipes': ['02_deep_c238_Rebuilt', '03_narrow_c41_Rebuilt', '04_IronK3p5_Parameter_Rebuilt'],
        'limits': ['The archived local proxy was not a fresh independent validation of the reconstructed models.',
                   'One platform result cannot identify a specific overfitting or bias mechanism.',
                   'A small score gain on this split does not prove all pool-weight changes or all architectures improve.',
                   'WF10 and Huber have no receipts in these four uploaded artifacts.'],
        'no_candidate_or_calibration_changes_from_this_feedback': True,
    })
    lines = ['2026-10-01 官方回执对应记录（用户提供，未登录查询）', '',
             '依据上传 ZIP 和内部 result.csv 的 SHA-256 双重核对候选；不是按文件名或 answer_sha256 猜测。', '',
             '文件前缀 | 候选 | 铁 WMAPE | 时长 WMAPE | 官方打印总分 | 相对 T2 96.5116']
    for r in all_records:
        rc = r['reported_receipt']
        lines.append(f"{r['uploaded_file'].split('_')[0]} | {r['label']} | {rc['wmape_iron']:.6f} | {rc['wmape_time']:.6f} | {rc['score']:.4f} | {r['score_delta_vs_previous_T2_96p5116']:+.4f}")
    lines.extend(['', '当前已知最佳：T2W07b 训练期校正版 = 96.5130，较原 T2 提高 0.0014。',
                  '铁 k=3.5 没有改善本次铁指标；组合版略低于只改时长的 W07b。',
                  '这四份附件是 W07b、窄深、铁线和组合；不是后来四候选合集里的 WF10/Huber。',
                  '保留平台打印总分；WMAPE 仅显示六位小数，重算总分可有末位差异。',
                  '原模型、代码、预测文件保持冻结；不把官方回执作为监督标签或校准目标。',
                  '数据版本来源证明和完整官方合规核验，不因本次得分自动获得确认。'])
    (ROOT / 'RESULTS.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    for directory in ('five_candidates_20260930', 'five_candidates_20260930_late', 'four_remaining_candidates_20260930'):
        release = REPO / 'releases' / directory
        status_path = release / 'SUBMISSION_STATUS.json'
        status = read(status_path) if status_path.exists() else {}
        status.update({'last_receipt_recorded_client_date': '2026-10-01',
                       'other_candidate_official_results_not_yet_received': False,
                       'official_receipt_record': 'research/submission_feedback_20261001/MATCHED_OFFICIAL_RECEIPTS.json',
                       'best_known_official_candidate': best['candidate'],
                       'best_known_official_score': best['reported_receipt']['score'],
                       'receipts_by_csv_sha256': {r['csv_sha256']: {'candidate': r['candidate'], 'reported_score': r['reported_receipt']['score']} for r in all_records},
                       'candidates_without_receipt': ['04_huber_c16_Rebuilt', '05_wf10_c66_Rebuilt']})
        save(status_path, status)
    print(json.dumps({'matched': len(records), 'best': best['candidate'], 'reported_score': best['reported_receipt']['score'],
                      'scores': {r['candidate']: r['reported_receipt']['score'] for r in all_records}}, ensure_ascii=False), flush=True)


def publish():
    head = git('rev-parse', 'HEAD')
    branch = git('branch', '--show-current')
    dirty = git('diff', '--name-status')
    staged = git('diff', '--cached', '--name-status')
    real_index = Path(git('rev-parse', '--git-path', 'index'))
    if not real_index.is_absolute():
        real_index = REPO / real_index
    index_hash = sha(real_index.read_bytes())
    parent = git('rev-parse', f'refs/heads/{BRANCH}')
    remote = git('ls-remote', '--heads', 'origin', BRANCH).split()[0]
    assert remote == parent, 'Remote advanced; do not overwrite it.'
    files = [ROOT / name for name in ['record_and_publish.py', 'MATCHED_OFFICIAL_RECEIPTS.json',
             'BEST_KNOWN_OFFICIAL_RESULT.json', 'FEEDBACK_INTERPRETATION.json', 'RESULTS.txt']]
    # Also retain the source and compact identity/format evidence for the four
    # alternatives from the prior turn. No results ZIPs or model weights.
    previous = REPO / 'research/remaining_four_20260930'
    for name in ['prepare_delivery.py', 'DELIVERY_MANIFEST.json', 'DELIVERY_VERIFICATION.json', 'DELIVERY_NOTE.txt']:
        path = previous / name
        if path.exists():
            files.append(path)
    names = [p.relative_to(REPO).as_posix() for p in files]
    alternate = ROOT / 'receipt_publish.index'
    assert not alternate.exists()
    env = dict(os.environ, GIT_INDEX_FILE=str(alternate))
    git('read-tree', parent, env=env)
    git('add', '--', *names, env=env)
    tree = git('write-tree', env=env)
    changes = set(git('diff-tree', '--no-commit-id', '--name-only', '-r', parent, tree, env=env).splitlines())
    assert changes == set(names)
    message = ('Match four uploaded candidates to official receipts; record W07b best at 96.5130\n\n'
               'Identify uploaded ZIP and inner CSV hashes before attaching user-pasted receipts. '
               'Record Iron-only 96.5114, W07b 96.5130, narrow 96.5067 and combination 96.5127, '
               'retain the previously matched deep 96.499 failure, and separate the unreported WF10/Huber candidates. '
               'Preserve printed-score rounding, frozen models and the original T2 parent. '
               'Publish source and compact evidence only; no raw data, row predictions or weights.\n')
    commit = git('commit-tree', tree, '-p', parent, input=message)
    git('update-ref', f'refs/heads/{BRANCH}', commit, parent)
    git('push', 'origin', f'{BRANCH}:refs/heads/{BRANCH}')
    assert git('ls-remote', '--heads', 'origin', BRANCH).split()[0] == commit
    assert git('rev-parse', 'HEAD') == head and git('branch', '--show-current') == branch
    assert git('diff', '--name-status') == dirty and git('diff', '--cached', '--name-status') == staged
    assert sha(real_index.read_bytes()) == index_hash
    receipt = {'branch': BRANCH, 'commit': commit, 'remote_verified': True,
               'root_checkout_and_index_preserved': True, 'published_files': names,
               'models_raw_data_and_result_zips_not_published': True}
    save(ROOT / 'GITHUB_RECORD.json', receipt)
    print(json.dumps({'commit': commit, 'branch': BRANCH, 'remote_verified': True}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    record()
    publish()
