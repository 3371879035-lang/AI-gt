import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def inventory(directory):
    result = {}
    for file in directory.rglob('*'):
        if file.is_symlink():
            raise RuntimeError(f'Symlink is outside this delivery contract: {file}')
        if file.is_file():
            result[file.relative_to(directory).as_posix()] = {'sha256': digest(file), 'size': file.stat().st_size}
    return result

def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['prepare', 'post'])
    mode = parser.parse_args().mode
    state = read(ROOT / 'evidence' / 'pre_slim_state.json')
    changes = read(ROOT / 'evidence' / 'slim_changes.json')
    candidate = Path(state['package'])
    original = Path(state['original_package'])
    original_zip = Path(state['original_zip'])
    backup_zip = Path(state['backup_zip'])
    expected = read(ROOT / 'evidence' / 'candidate_manifest.json')
    validation = read(ROOT / 'evidence' / 'independent_verification.json')
    assert validation['passed'] and all(validation['gates'].values()), 'Full validation failed'
    assert digest(backup_zip) == state['original_sha256'], 'Backup ZIP changed'
    assert inventory(candidate) == expected, 'Validated candidate directory changed'
    assert digest(Path(changes['slim_zip'])) == changes['slim_zip_sha256'], 'Validated ZIP changed'
    assert len(expected) == 191
    alias_sha = '0208ac203b37fc23c09905620287097567e9c78e555d4c6b0eb13d61c8c4c52c'
    assert digest(ROOT / 'alias_run_out' / 'result.csv') == alias_sha
    assert digest(ROOT / 'alias_base_out' / 'result.csv') == alias_sha
    if mode == 'prepare':
        assert digest(original_zip) == state['original_sha256'], 'Original ZIP changed externally'
        assert inventory(original) == state['original_files'], 'Original folder changed externally'
        target = ROOT / 'deployment' / original.name
        assert not target.exists(), 'Deployment staging must be absent'
        assert not (ROOT / 'backup' / '原作品目录').exists(), 'Original-directory backup must be absent'
        shutil.copytree(candidate, target)
        assert inventory(target) == expected
        save(ROOT / 'evidence' / 'promotion_preflight.json', {
            'passed': True, 'checked_at': time.time(), 'deployment_copy': str(target),
            'original_files_unchanged': True, 'complete_backup_zip_hash_matches': True,
            'full_validation_passed': True, 'candidate_sha256': changes['slim_zip_sha256'],
            'aliases_exact': True})
        print('PROMOTION_PREFLIGHT_PASS')
        return
    archived = ROOT / 'backup' / '原作品目录'
    checks = {
        'deployed_zip_exact': digest(original_zip) == changes['slim_zip_sha256'],
        'deployed_folder_exact': inventory(original) == expected,
        'original_directory_backup_exact': inventory(archived) == state['original_files'],
        'original_zip_backup_exact': digest(backup_zip) == state['original_sha256'],
        'final_result_csv_exact': digest(original / 'AIC-2026-53177580-结果文档' / 'result.csv') ==
                                  validation['reference_csv_sha256'],
    }
    assert all(checks.values()), checks
    record = {'passed': True, 'checks': checks, 'finished_at': time.time(),
              'final_folder': str(original), 'final_zip': str(original_zip),
              'backup_folder': str(archived), 'backup_zip': str(backup_zip),
              'final_zip_sha256': digest(original_zip), 'final_csv_sha256': validation['reference_csv_sha256']}
    save(ROOT / 'evidence' / 'promotion_verification.json', record)
    changes['validation_status'] = 'PASS'
    changes['deployment_status'] = 'PROMOTED'
    changes['deployment_verification'] = record
    save(ROOT / 'evidence' / 'slim_changes.json', changes)
    full = next(r for r in validation['runtime']['runs'] if r['mode'] == 'full')
    lines = [
        '复赛作品材料精简完成报告',
        '',
        '已替换原提交目录及作品材料 ZIP；完整原包与原目录已在提交目录外保留。',
        f'当前目录：{original}', f'当前 ZIP：{original_zip}',
        f'原版备份目录：{archived}', f'原版备份 ZIP：{backup_zip}',
        '',
        '精简统计：349 个文件变为 191 个，删除 159 个历史文件，新增 1 个无损 metadata 验证工具。',
        '未压缩体积：75,752,952 -> 25,521,906 字节。',
        'ZIP 体积：27,230,347 -> 20,557,207 字节。',
        '删除对象：65 组未用暖启动 checkpoint、12 个未用历史部署 checkpoint、未用折 manifest 和历史过程记录。',
        '三份父代 metadata 仅去重存储；完整展开后的原字段、类型及值完全一致。',
        '保留 48 个参数文件，参数字节未变；保留训练与推理代码、报告、README、依赖及最终结果。',
        '181 份数组属于预测缓存与验收参照，不称为训练权重。',
        '',
        '删除后验证：',
        '冻结参数推理成功；两项旧入口别名推理成功。',
        '在新建空目录中完整重训 Iron、E235 及 181 个时间专家。',
        '181/181 时间专家输出完全一致；Iron、E235 输出最大绝对差均为 0。',
        '独立重新组装的 CSV、完整重训 CSV、冻结推理 CSV 与交付 CSV 逐字节相同。',
        'E235 使用随包交付的自训练初始化参数进行固定 11 epoch 暖启动 refit；不声称全部祖先从随机初始化重训。',
        f'本次 full 运行耗时：{full["seconds"]:.2f} 秒。',
        '工程检查：13 passed，2 skipped。',
        '此次复用已核验的 CPU 依赖虚拟环境；模型训练输出目录为本次新建。',
        '运行使用 Python 级旧工作区访问与网络隔离，不声称操作系统级容器隔离。',
        '',
        f'最终 CSV SHA-256：{record["final_csv_sha256"]}',
        f'最终 ZIP SHA-256：{record["final_zip_sha256"]}',
        '',
        f'详细删除及修改记录：{ROOT / "evidence" / "slim_changes.json"}',
        f'独立运行核验：{ROOT / "evidence" / "independent_verification.json"}',
        f'最终路径与备份核验：{ROOT / "evidence" / "promotion_verification.json"}',
    ]
    (ROOT / '精简完成报告.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(json.dumps(record, ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()
