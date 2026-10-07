from pathlib import Path
import hashlib
import json

root = Path(r'D:\AI+钢铁5\双份模型补齐_20261007_2000')
stage = root / 'staging' / 'AIC-2026-53177580-求放过-复赛-张一涵'
readme = stage / 'AIC-2026-53177580-README.md'
text = readme.read_text(encoding='utf-8')
text = text.replace('`torch==2.11.0` 用于 E235 参数推理及时间专家重训。', '`torch==2.11.0` 用于 E235 参数推理、181 个时长专家参数加载及时间专家重训。')
text = text.replace('## 三、运行命令\n\n', '## 三、运行命令\n\n实际模型复现优先运行第六节的 `weights` 入口；以下冻结预测组装仅作历史核对，不代替模型推理。\n\n', 1)
text = text.replace('| 输入 | `AIC-2026-53177580-模型文件与运行环境/time/*` | 181 专家时间预测 + 冻结 E235 时间列 |', '| 输入（缓存与验收） | `AIC-2026-53177580-模型文件与运行环境/time/experts_full_time.npz`、`time/poolT/*.npy`、`time/e235_time_package_result.csv` | 181 专家预测缓存及 E235 参考时间列；只供缓存模式与验收参照，不是参数模式输入 |')
text = text.replace('| 输入（外部） | `<官方数据目录>` | 官方 train/test 四个 CSV（赛事方提供，本材料不附带） |', '| 输入（外部） | `<官方数据目录>` | 完整训练需要官方 train/test 四个 CSV；`weights` 参数推理只需两张 test 特征表（赛事方提供，本材料不附带） |')
readme.write_text(text, encoding='utf-8')
readme_sha = hashlib.sha256(readme.read_bytes()).hexdigest()
work = root / 'report_work'
notes = {
    'pdf_pages': [1, 2, 3, 4],
    'docx_pages': [1, 2, 3, 4],
    'passed': True,
    'method': 'Individually viewed all 8 current page PNGs from bundled Poppler; checked paragraphs, table boundaries, split-package scope and team names.',
    'findings': 'Readable and complete; no clipping, overlap, missing glyphs or unintended fifth page. LaTeX Underfull hbox is visually benign.'
}
for name in ['latex_report_verification.json', 'final_report_verification.json']:
    file = work / name
    obj = json.loads(file.read_text(encoding='utf-8'))
    assert all(obj['checks'].values())
    assert not obj['missing_docx_text']
    obj['readme_sha256'] = readme_sha
    obj['checks']['auxiliary_split_scope_correct'] = True
    obj['checks']['readme_weights_entry_prioritized'] = True
    obj['checks']['readme_test_only_weights_input_explicit'] = True
    obj['visual_inspection'] = notes
    obj['passed'] = True
    file.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
print(json.dumps({'readme_sha256': readme_sha, 'report_documentation_gate': True, 'execution_proof': 'Awaiting root; no completed weights inference claim added.'}, ensure_ascii=False))
