"""Verify existing artifacts and close the authorized finite research task.

No model fitting, inference, competition upload, or process termination occurs.
"""
from datetime import datetime
from pathlib import Path
import csv
import hashlib
import io
import math
import zipfile

from common import ROOT, alive, read, sha, write


def main():
    now = datetime.now().astimezone()
    deadline = datetime.fromisoformat('2026-10-02T22:00:00+08:00')
    assert now >= deadline
    state = read(ROOT / 'CURRENT_PHASE.json')
    phase = ROOT / state['phase']
    assert state['root_current_phase_review_complete'] and state['audit_completed']
    assert not alive(state['driver_identity']) and not alive(state['audit_identity'])
    assert state['own_running_workers'] == 0 and state['own_queued_jobs'] == 0
    audit = read(phase / 'AUDIT_COMPLETED.json')
    assert audit['passed'] and audit['artifacts'] == 74
    assert audit['full_trajectory_replays'] == 9
    registry = read(ROOT / 'PHASES_REVIEWED.json')
    manifest = read(ROOT / 'DELIVERY_2200_MANIFEST.json')
    assert registry['total_actual_unique_jobs_reviewed'] == 2619
    verified = []
    for entry in manifest['candidates']:
        archive_path = Path(entry['zip_path'])
        build = Path(entry['source_and_model_build'])
        ready = read(build / 'READY_SUBMISSION.json')
        recipe = read(build / 'recipe.json')
        assert sha(archive_path) == entry['zip_sha256'] == ready['zip_sha256']
        assert sha(build / 'recipe.json') == entry['recipe_sha256']
        assert sha(ROOT / 'full_export_v7' / 'export.py') == entry['exporter_source_sha256']
        assert sha(build / 'head_source' / recipe['model_entry']) == recipe['model_sha256']
        assert ready['full_fixed_fit_complete']
        assert ready['fresh_process_csv_exact'] and ready['fresh_process_zip_exact']
        assert sha(build / 'TRAINING_RECEIPT.json') == ready['receipt_sha256']
        assert sha(build / 'LOCKS.json') == ready['lock_sha256']
        locks = read(build / 'LOCKS.json')
        for relative_path, digest in locks.items():
            locked_path = (build / relative_path).resolve()
            assert locked_path.is_relative_to(build.resolve())
            assert sha(locked_path) == digest
        with zipfile.ZipFile(archive_path) as archive:
            assert archive.namelist() == ['result.csv']
            raw = archive.read('result.csv')
        assert hashlib.sha256(raw).hexdigest() == entry['result_sha256'] == ready['result_sha256']
        rows = list(csv.reader(io.StringIO(raw.decode('utf-8-sig'))))
        assert rows[0] == ['sample_id', 'pred_tap_iron', 'pred_tap_time_len']
        assert len(rows) == 323 and all(len(row) == 3 for row in rows[1:])
        assert len({row[0] for row in rows[1:]}) == 322
        assert all(math.isfinite(float(value)) and float(value) > 0
                   for row in rows[1:] for value in row[1:])
        for folder in ('submission', 'fresh_verification'):
            receipt = read(build / folder / 'INFERENCE_RECEIPT.json')
            assert receipt['result_sha256'] == entry['result_sha256']
            assert receipt['zip_sha256'] == entry['zip_sha256']
            assert receipt['model_sha256'] == sha(build / 'head.pkl')
        verified.append(dict(candidate=entry['candidate'], zip_path=str(archive_path),
                             zip_sha256=entry['zip_sha256'], result_sha256=entry['result_sha256'],
                             recipe_sha256=entry['recipe_sha256'], source_job=entry['source_job'],
                             fixed_steps=entry['fixed_steps'], rows=322,
                             original_fresh_process_receipts_verified=True))
    assert len(verified) == 2 and manifest['qualified_new_improvements'] == 0
    cleanup = read(ROOT / 'AUTOMATION_CLOSEOUT.json')
    assert cleanup['automation_id'] == '10-1-20' and cleanup['delete_status'] == 'deleted'
    report = dict(status='COMPLETED_AT_2200_WITH_NO_QUALIFIED_NEW_IMPROVEMENT',
                  finalized_at=now.isoformat(), actual_unique_jobs_reviewed=2619,
                  includes_controls_and_refits_not_independent_algorithms=True,
                  qualified_new_improvements=0, complete_unproven_risk_candidates=verified,
                  five_qualified_candidates_available=False,
                  historical_best=manifest['historical_official_best'],
                  current_matched_local_winner_delta=manifest['failed_current_winner_vs_matched_local_strong'],
                  limitations=manifest['limitations'],
                  current_driver_alive=False, current_audit_alive=False,
                  own_workers=0, own_queue=0, processes_terminated=0,
                  new_training_started=False, competition_uploaded=False,
                  other_AI_tasks_unchanged=True, automatic_next_day_extension=False,
                  automation_cleanup=cleanup,
                  reproduction_manifest=str(ROOT / 'DELIVERY_2200_MANIFEST.json'),
                  latest_remote_verified_git_record=str(ROOT / 'GITHUB_RECORD.json'))
    write(ROOT / 'DELIVERY_2200_FINAL.json', report)
    state.update(status='completed_2200_no_qualified_new_improvement',
                 checked_at=now.isoformat(), finalized=True,
                 final_delivery_report='DELIVERY_2200_FINAL.json',
                 current_driver_alive=False, current_audit_alive=False,
                 future_training_authorized=False, automatic_next_day_extension=False,
                 automation_cleanup_status='deleted_only_10-1-20')
    write(ROOT / 'CURRENT_PHASE.json', state)
    settings = read(ROOT / 'SETTINGS.json')
    settings.update(task_completed=True, future_training_authorized=False,
                    completed_at=now.isoformat(), automatic_next_day_extension=False)
    write(ROOT / 'SETTINGS.json', settings)
    supervisor = ROOT / 'SUPERVISOR.txt'
    previous = supervisor.read_text(encoding='utf-8')
    supervisor.write_text(
        '本任务已于2026年10月2日北京时间22点验收结束。未取得合格的新改进；'
        '两份工程完整风险候选及复现证据见DELIVERY_2200_FINAL.json和DELIVERY_2200_MANIFEST.json。'
        '本任务无活动worker/queue，未终止任何进程。定时监督10-1-20已依应用的已完成任务清理规则删除；'
        '其他对话与dream-rsi-2未改动。未经新的用户授权不得恢复训练或延长至次日。\n\n'
        '以下为历史监督指令，仅留证，不作为继续工作的授权：\n' + previous,
        encoding='utf-8')
    print(dict(status=report['status'], verified_risk_zips=2,
               qualified_new_improvements=0, other_tasks_unchanged=True))


if __name__ == '__main__':
    main()
