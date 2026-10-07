"""Record measured cleanup and retained baseline, after remote recovery and inference."""
import argparse, csv, datetime, hashlib, json, os, shutil
from pathlib import Path
BASE = Path(__file__).resolve().parent
ROOTS = [Path('D:/AI+钢铁' + (str(i) if i else '')) for i in range(6)]
def load(name):
    return json.loads((BASE / name).read_text(encoding='utf-8-sig'))
def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        while data := f.read(4 * 1024 * 1024):
            h.update(data)
    return h.hexdigest()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--baseline-result', type=Path, required=True)
    a = ap.parse_args()
    local, remote, restored, source = (load(n) for n in ['LOCAL_BACKUP_VERIFIED.json', 'REMOTE_BACKUP_VERIFIED.json', 'REMOTE_RESTORE_VERIFIED.json', 'SOURCE_PUSH_VERIFIED.json'])
    cleanup, staging, inventory = (load(n) for n in ['CLEANUP_EXECUTION.json', 'STAGING_CLEANUP_VERIFIED.json', 'INVENTORY_SUMMARY.json'])
    assert local['passed'] and remote['all_remote_sha256_verified'] and restored['passed'] and source['passed']
    failures = [r for r in cleanup['results'] if not r['deleted']]
    assert not failures, failures
    final = ROOTS[0] / '决赛'
    manifest = json.loads((final / 'BASELINE_MANIFEST.json').read_text(encoding='utf-8'))
    package = ROOTS[5] / '复赛提交文档/AIC-2026-53177580-求放过-复赛-张一涵-作品材料.zip'
    assert sha(package) == manifest['baseline_submission_zip_sha256']
    assert sha(a.baseline_result) == manifest['result_csv_sha256']
    with a.baseline_result.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 322
    for name, digest in manifest['official_data_sha256'].items():
        assert sha(final / '官方数据' / name) == digest
    assert Path(manifest['runtime_kept']).is_file()
    pointer = ('# 历史目录归档入口\n\n'
               '该目录的大型历史实验已迁入私有 GitHub 归档，原路径、文件哈希、训练参数、结果和失败记录均可按索引恢复。\n\n'
               f'源码与索引：{source["url"]}\n\n完整快照：{remote["release_url"]}\n\n'
               '本地恢复工具与核验记录：`D:\\钢铁归档_20261007`。\n\n'
               '决赛入口：`D:\\AI+钢铁\\决赛`。复赛最终材料和验收环境继续保留在钢铁5。\n')
    for root in ROOTS[1:]:
        out = root / '历史归档入口.md'
        assert not out.exists(), out
        out.write_text(pointer, encoding='utf-8')
    remaining = {}
    for root in ROOTS:
        size = count = 0
        for folder, dirs, files in os.walk(root, followlinks=False):
            dirs[:] = [d for d in dirs if not (Path(folder) / d).is_symlink() and not (Path(folder) / d).is_junction()]
            for name in files:
                p = Path(folder) / name
                if p.is_symlink():
                    continue
                size += p.stat().st_size
                count += 1
        remaining[root.name] = {'bytes': size, 'files': count}
    before = inventory['disk_free_before']
    after = shutil.disk_usage('D:/').free
    report = {
        'completed_at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'passed': True, 'original_roots': inventory['roots'], 'remaining_roots': remaining,
        'disk_free_before': before, 'disk_free_after': after, 'net_disk_free_increase': after - before,
        'original_cleanup_bytes': sum(r['bytes'] for r in cleanup['results']),
        'source_url': source['url'], 'source_commit': source['commit'], 'release_url': remote['release_url'],
        'remote_asset_count': len(remote['assets']), 'remote_bytes': remote['total_remote_bytes'],
        'snapshot_file_count': local['snapshot_files'], 'remote_readback_passed': True,
        'submission_zip': str(package), 'submission_sha256': sha(package),
        'final_workspace': str(final), 'post_cleanup_baseline_result': str(a.baseline_result),
        'post_cleanup_csv_sha256': sha(a.baseline_result), 'post_cleanup_csv_rows': len(rows),
        'runtime_preserved': manifest['runtime_kept'], 'no_new_research_training_or_competition_upload': True,
        'submitted_model_retraining_executed_for_audit': True,
        'primary_git_metadata_and_tracked_source_retained': True,
        'staging_object_parts_removed': all(not p.exists() for p in (BASE / 'assets').glob('steel_objects_*.zip')),
        'omissions': 'Reinstallable dependency environments and Python caches; package versions exported. Primary .git retained locally; named branch histories saved in Git bundles.'
    }
    (BASE / '整理完成报告.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    lines = ['# 钢铁六目录整理完成记录', '',
             f'实测 D 盘净新增可用空间：{(after-before)/2**30:.2f} GiB；当前可用：{after/2**30:.2f} GiB。', '',
             f'私有源码归档：{source["url"]}', '', f'完整历史快照：{remote["release_url"]}', '',
             f'归档覆盖 {local["snapshot_files"]:,} 个文件路径；全部远端附件 SHA256 核对通过，独立下载恢复复赛原 ZIP 通过。', '',
             '| 目录 | 整理前 GiB | 整理后 GiB |', '| --- | ---: | ---: |']
    for name, r in remaining.items():
        lines.append(f'| {name} | {inventory["roots"][name]["bytes"]/2**30:.3f} | {r["bytes"]/2**30:.3f} |')
    lines += ['', '保留主仓库 Git 与受版本管理的源码、复赛提交文档、已验收环境、官方四表以及新决赛入口。重复内容在云端按 SHA256 去重；不同内容和失败记录保留。第三方依赖安装目录及字节码缓存不归档，版本记录可用于重新安装。', '',
              f'复赛材料：`{package}`，SHA256 `{sha(package)}`。', '',
              f'清理完成后再从模型参数运行的结果：`{a.baseline_result}`。322 行 CSV SHA256 `{sha(a.baseline_result)}`，与原提交逐字节一致。', '',
              '恢复说明见本目录 `ARCHIVE_README.md`。先下载 Release 附件，再使用 `restore_archive.py` 恢复到全新目录；不覆盖当前目录。', '',
              '一次并行上传曾误判未关闭分卷；哈希门禁阻止清理，该错误副本已删除并重新上传验证。另一次网络超时留下starter上传占位，核对进程已结束后，仅移除自己的失败占位并重传。诊断与修复记录保留。此次没有新增研究模型训练、比赛上传或更改原模型参数；执行了已提交模型的独立参数推理和复现重训，证据另存。']
    (BASE / '整理完成报告.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k not in ('original_roots', 'remaining_roots')}, ensure_ascii=False, indent=2))
if __name__ == '__main__':
    main()
