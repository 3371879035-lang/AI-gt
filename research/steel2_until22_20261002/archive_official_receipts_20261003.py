"""Archive human-supplied receipts separately from model-selection evidence."""
from pathlib import Path
from datetime import datetime, timezone
from decimal import Decimal
import hashlib
import json
import zipfile

ROOT = Path(__file__).resolve().parent
index = json.loads((ROOT / 'USER_REQUESTED_CANDIDATES_INDEX.json').read_text('utf-8-sig'))
by_id = {c['candidate']: c for c in index['candidates']}
inputs = [
    ('E235_WarmExpertSharpness_FullRefit', '0.035057', '0.034671', '96.5136'),
    ('E217_CorrectedPooledControl', '0.035057', '0.034776', '96.5084'),
]
answer_sha = 'ef2a5fa946f504b39e952c0d27875e0fd563e0800fdeaa6b85ea1dc82bcc03d7'
receipts = []
for candidate, iron, time, score in inputs:
    frozen = by_id[candidate]
    path = Path(frozen['zip'])
    zip_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    if zip_sha != frozen['zip_sha256']:
        raise RuntimeError('Submission ZIP changed: ' + candidate)
    with zipfile.ZipFile(path) as archive:
        if archive.namelist() != ['result.csv'] or archive.testzip() is not None:
            raise RuntimeError('Unexpected submission package structure')
        csv_sha = hashlib.sha256(archive.read('result.csv')).hexdigest()
    if csv_sha != frozen['csv_sha256']:
        raise RuntimeError('Submission CSV changed: ' + candidate)
    calculated = Decimal('100') * (1 - (Decimal(iron) + Decimal(time)) / 2)
    delta = Decimal(score) - Decimal('96.5134')
    receipts.append({
        'candidate': candidate, 'zip': str(path), 'zip_sha256': zip_sha,
        'csv_sha256': csv_sha, 'receipt_source': 'user message 2026-10-03 Asia/Shanghai',
        'platform_independently_queried': False,
        'package_association': 'explicit user link; local ZIP and CSV hashes verified',
        'split': 'synthetic_round2_v2', 'samples': 322,
        'wmape_iron_reported': iron, 'wmape_time_reported': time,
        'score_reported': score, 'score_from_rounded_wmape': str(calculated),
        'delta_vs_previous_user_reported_best_96p5134': str(delta),
        'receipt_answer_sha256': answer_sha,
        'receipt_answer_sha256_is_not_submission_zip_digest': True,
        'fit_epoch_calibration_policy_reward_usage': False,
        'official_result_does_not_validate_stable_local_gain': True,
    })
record = {
    'recorded_at_utc': datetime.now(timezone.utc).isoformat(),
    'receipts': receipts,
    'untested_in_this_report': ['E215_IndividualExpertSupervision'],
    'highest_known_user_reported_score': '96.5136',
    'highest_known_candidate': inputs[0][0],
    'leader_score_from_last_user_screenshot': '96.5361',
    'leader_score_not_live_verified': True,
    'gap_to_last_screenshot_leader': '0.0225',
    'previous_known_best': '96.5134',
    'local_parent_comparison_preserved': True,
    'frozen_models_source_training_records_unchanged': True,
    'training_or_automation_restarted': False,
    'raw_rows_predictions_labels_weights_publish': False,
}
(ROOT / 'OFFICIAL_RECEIPTS_20261003.json').write_text(
    json.dumps(record, ensure_ascii=False, indent=2) + '\n', 'utf-8')
summary = '''# 2026-10-03 用户提供的两次提交回执

回执来自用户消息，未另行查询官方平台。用户明确给出两个包的路径，本次已核对原 ZIP 和 result.csv 哈希。记录仅用于提交归档，不进入拟合、校准、选 epoch、policy reward 或重新排序本地开发证据。

| 候选 | 铁 WMAPE | 时长 WMAPE | 用户回执分数 | 对此前已知 96.5134 | ZIP SHA256 前16位 |
|---|---:|---:|---:|---:|---|
| E235 温启动专家 SAM 学习 | 0.035057 | 0.034671 | 96.5136 | +0.0002 | 010e0e6acd4cf612 |
| E217 专家联合监督 | 0.035057 | 0.034776 | 96.5084 | -0.0050 | 6a068fc87c4e3920 |

当前最高已知用户回执是 E235 96.5136。与用户上一张榜单截图第一名 96.5361 相差 0.0225；未实时核查榜单，不能把该第一名视作始终不变。E215 此次没有官方回执。两次的 receipt answer_sha256 相同，不拿它代替各自的 ZIP 或 CSV 哈希。

## 本地与官方证据的含义

- E235 初测对同划分同 recipe 本地 W07 父三折 +0.001803/+0.000364/+0.004460，平均 +0.002209；另一次训练顺序确认 -0.011363/+0.002072/-0.016770。官方这一次 +0.0002 并没有消除不稳定性证据。
- E217 初测 +0.001645/0/+0.003939，平均 +0.001862；没有额外独立确认。用户回执96.5084低于此前已知最好结果，不能再描述为有明确官方收益。
- 本地差值的对照是折内重建 W07；上述官方变化的对照是用户先前已知最高96.5134，二者不是同一实验，不能直接计算一条“本地到官方”的预测误差公式。
- 两者部署时在全部2754行官方训练数据上按内部 selection 中位数固定轮数重训，训练样本量和初始化状态不同于开发阶段。此变化已留证，但没有给它单独的独立泛化确认。保存加载一致只能证明冻结推理可复现。
- 516个完成运行含16个已排除的BN实现缺陷数值记录；500个有效记录涉及188个配置/机制臂，反复使用开发折，不是500个独立世界。开发集选择偏差是实际限制，但不能凭这两个回执证明全部偏差来自过拟合。
- RESEARCH_CONTROLLER_AUDIT 和 FINAL_REPORT 已确认完整 Dream-RSI/RRSI 未集成。不能把有限调度回放、Codex手工提案和daemon执行称为完整论文系统，也不能宣称原算法已经失败。

## 后续研究应改变什么（仅建议，未启动）

研究重点应从继续扩大配置数转为验证学习组件是否转移到新训练划分与部署条件。先将相同父子 recipe、学习目标、早停与全量 refit 状态逐项对齐，并把已有的层级PC、Attention、专家监督相对精确机制对照的增益整理为因果档案。新的监督、表征或骨干改动应绑定可检验的欠拟合/泛化/机制假说。

此前已用过的行、fold、seed不能改名为未触碰留出。重划分只能作为新的稳定性压力测试，不能消除历史开发选择偏差。正式闭环需实现实际可执行的父子发现树、反馈分析与分支推进/剪枝；禁止用官方回执拟合该控制器。任何接入开源控制器都应另行核对源码、接口和数据边界，不调用收费模型API。

本次仅归档回执与交付源码，不重启已关闭的训练会话或自动监督。完整哈希、原始报告精度及来源字段见 OFFICIAL_RECEIPTS_20261003.json。
'''
(ROOT / 'OFFICIAL_RECEIPTS_20261003.md').write_text(summary, 'utf-8')
print(json.dumps({'status': 'archived_and_hash_verified',
                  'highest_known_user_reported_score': record['highest_known_user_reported_score'],
                  'candidates': [r['candidate'] for r in receipts],
                  'models_or_fit_records_modified': False}, ensure_ascii=False))
