from pathlib import Path
from datetime import datetime, timezone
import hashlib, json, os, shutil, zipfile

ROOT = Path(__file__).resolve().parent
BASE = Path(r'D:\AI+钢铁5\复赛提交文档')
TEAM = 'AIC-2026-53177580-求放过-复赛-张一涵'
README = 'AIC-2026-53177580-README.md'
MAIN = 'AIC-2026-53177580-求放过-复赛-作品材料.zip'
CODE = 'AIC-2026-53177580-算法代码'
MODELS = 'AIC-2026-53177580-模型文件与运行环境'
PARAMS = 'AIC-2026-53177580-训练好的模型参数文件.zip'
SOURCE = 'AIC-2026-53177580-可复现训练脚本及推理代码.zip'
SCREENSHOT = BASE / 'AIC-2026-53177580-求放过-复赛-作品材料' / TEAM
CANONICAL = BASE / TEAM
ARCHIVE = BASE / MAIN
OLD_SHA = '0c12d52cc4565081d51f6c7a0fb0674651da05018fe5a9ec762c6318af3be1d9'

def sha(data):
    return hashlib.sha256(data).hexdigest()

def digest(path):
    return sha(Path(path).read_bytes())

def file_map(folder):
    return {p.relative_to(folder).as_posix(): digest(p) for p in folder.rglob('*') if p.is_file()}

assert digest(ARCHIVE) == OLD_SHA, 'Current formal archive changed; re-audit instead of replacing it.'
paths = [SCREENSHOT / README, CANONICAL / README]
assert all(p.is_file() and p.resolve().is_relative_to(BASE.resolve()) for p in paths)
before = {str(SCREENSHOT): file_map(SCREENSHOT), str(CANONICAL): file_map(CANONICAL)}
shutil.copy2(paths[0], ROOT / 'backup' / '截图目录原README.md')
shutil.copy2(paths[1], ROOT / 'backup' / '正式目录原README.md')
shutil.copy2(ARCHIVE, ROOT / 'backup' / MAIN)

# Keep the technical content and the user's edits; replace only the obsolete delivery sections.
original = paths[0].read_text('utf-8-sig')
intro, body = original.split('## 一、目录结构', 1)
_, remainder = body.split('## 二、运行环境与依赖安装', 1)
technical, old_eight = remainder.split('## 八、两个辅助分类分包', 1)

section_one = r'''## 一、目录结构与首次使用

正式提交材料统一放在 `AIC-2026-53177580-求放过-复赛-张一涵` 队伍根目录内，并通过完整的 `AIC-2026-53177580-求放过-复赛-作品材料.zip` 交付。两个分类ZIP位于该主包内部、队伍根目录同一层；不依赖主包外的参数包或脚本包。技术报告仅提交PDF，不含Word或TeX源文件。

本材料有两种正常的目录状态：主ZIP刚解压时，代码和参数保存在两个内部分类ZIP中；把两个分类ZIP合并解压后，根目录增加“算法代码”和“模型文件与运行环境”两个展开目录。已经完整展开的目录可直接执行后文命令，无需再次解压。

```text
AIC-2026-53177580-求放过-复赛-张一涵/
├─ AIC-2026-53177580-README.md
├─ AIC-2026-53177580-技术方案.pdf
├─ AIC-2026-53177580-训练好的模型参数文件.zip
├─ AIC-2026-53177580-可复现训练脚本及推理代码.zip
├─ AIC-2026-53177580-算法代码/                 两个内部ZIP合并解压后出现
├─ AIC-2026-53177580-模型文件与运行环境/       两个内部ZIP合并解压后出现
└─ AIC-2026-53177580-赛题结果文档/
   ├─ 求放过_bf_tap_predict_round2.zip        原评分结果ZIP，仅含result.csv
   └─ result.csv                              同一原结果CSV
```

### 首次合并解压

如果尚未出现上面的“算法代码”和“模型文件与运行环境”展开目录，请先执行以下命令，再安装依赖或运行训练、推理。两分类ZIP内部均带同名队伍根目录，因此从当前队伍根目录解压时，目标必须是它的上级目录；不要解压成“队伍目录/队伍目录”两层嵌套。

```powershell
Set-Location -LiteralPath '<主ZIP解压后的队伍目录>'
python -X utf8 -c "from pathlib import Path;from zipfile import ZipFile;r=Path.cwd();names=['AIC-2026-53177580-训练好的模型参数文件.zip','AIC-2026-53177580-可复现训练脚本及推理代码.zip'];[(ZipFile(r/n).extractall(r.parent)) for n in names];assert (r/'AIC-2026-53177580-算法代码/reproduce_end_to_end.py').is_file();assert (r/'AIC-2026-53177580-模型文件与运行环境/time/weights/MODEL_MANIFEST.json').is_file();print('MERGED_OK:',r)"
```

完成后仍以同一个队伍根目录为工作目录。后文所有相对路径均指合并解压后的队伍根目录；每个独立命令示例应从此根目录开始，不继承前一个示例的 `cd` 状态。

合并后的主要代码及模型路径为：

| 路径 | 用途 |
|---|---|
| `AIC-2026-53177580-算法代码/iron_pipeline/` | 独立Iron冷训练、参数推理及数值复核 |
| `AIC-2026-53177580-算法代码/time_pipeline/重训专家/` | 181个时长专家的实际训练、参数导出和参数加载推理 |
| `AIC-2026-53177580-算法代码/e235_warm_expert/` | E235最终参数、必要父模型及规范推理入口 |
| `AIC-2026-53177580-算法代码/e235_warm_expert_train/` | E235可复现训练脚本、本队自训练初始化及必要训练前置 |
| `AIC-2026-53177580-算法代码/reproduce_end_to_end.py` | weights、frozen、full端到端调度入口 |
| `AIC-2026-53177580-模型文件与运行环境/AIC-2026-53177580-requirements.txt` | 运行依赖清单；该文件包含在内部脚本ZIP中 |
| `AIC-2026-53177580-模型文件与运行环境/time/weights/` | 181份实际训练后的参数及MODEL_MANIFEST.json |

已训练参数和训练脚本按两个ZIP分类，展开后保留原相对路径。E235的参数也分布在“算法代码”子包中，具体文件类别和训练入口请以第七节的逐组件对应表为准。

'''

section_eight = r'''## 八、主包内部的两个分类ZIP

两个分类ZIP都包含在正式的 `AIC-2026-53177580-求放过-复赛-作品材料.zip` 中，与PDF、README和“赛题结果文档”目录处于同一个队伍根目录内。只需上传完整作品材料主ZIP，无需分别提交这两个内部ZIP。

| 内部分类ZIP | 内容与边界 |
|---|---|
| `AIC-2026-53177580-训练好的模型参数文件.zip` | 原48个 `.pt` / `.joblib` 参数或拟合对象，加新增181个时长专家 `.pt`，合计229个；包括最终部署参数、必要本队初始化、预处理和父对象，并附必要加载JSON清单。229不是229个独立最终模型；预测缓存不归类为参数。 |
| `AIC-2026-53177580-可复现训练脚本及推理代码.zip` | 数据读取、特征构建、实际训练、参数加载、推理与校验代码、requirements、配置及明确分类的必要训练辅助材料和预测缓存；不包含 `.pt` / `.joblib` 参数文件。 |

参数ZIP单独没有运行代码，脚本ZIP单独没有已训练参数和暖启动所需对象。首次使用必须将两者合并解压到同一个队伍根目录，方法见第一节；目录已经完整展开时，可直接执行后文命令。展开目录与同层分类ZIP是同一套文件的两种保存方式，不是两套不同的模型或候选。

两个分类ZIP合并后恢复“算法代码”和“模型文件与运行环境”的完整目录树；PDF、根README和原赛题结果由外层主包提供。E235和181个时长专家均同时交付已训练参数与可复现训练入口，预测数组仍明确标为缓存或验收参照。

正式材料只保留PDF技术报告，不提交Word、TeX或编译辅助文件。评分结果CSV和原结果ZIP、模型参数、训练源码及两个内部ZIP保持原字节；本次修改只更新README的交付结构和使用说明。
'''

updated = intro + section_one + '## 二、运行环境与依赖安装' + technical + section_eight
updated = updated.replace('## 三、运行命令\n\n实际模型复现', '## 三、运行命令\n\n请先确认第一节所述代码和模型目录已完整展开。实际模型复现')
assert updated.count('## 一、') == 1 and updated.count('## 八、') == 1
assert '辅助ZIP位于完整作品材料包之外' not in updated
assert '完整包旁边另外提供' not in updated
new_bytes = updated.encode('utf-8')
(ROOT / README).write_bytes(new_bytes)

candidate = ROOT / MAIN
key = TEAM + '/' + README
with zipfile.ZipFile(ARCHIVE) as old, zipfile.ZipFile(candidate, 'w') as new:
    assert old.testzip() is None
    old_bytes = {i.filename: old.read(i.filename) for i in old.infolist()}
    assert len(old_bytes) == 6 and key in old_bytes
    for info in old.infolist():
        new.writestr(info, new_bytes if info.filename == key else old_bytes[info.filename])
with zipfile.ZipFile(candidate) as new:
    assert new.testzip() is None
    new_map = {n: new.read(n) for n in new.namelist()}
    changed = [n for n in old_bytes if old_bytes[n] != new_map[n]]
    assert set(new_map) == set(old_bytes) and changed == [key]
    assert all(new_map[n] == old_bytes[n] for n in old_bytes if n != key)

# Publish the two README copies and the archive only after their byte-level checks passed.
assert digest(ARCHIVE) == OLD_SHA
for folder in (SCREENSHOT, CANONICAL):
    assert file_map(folder) == before[str(folder)], 'A delivery directory changed concurrently.'
for p in paths:
    tmp = p.with_name(p.name + '.updating')
    assert not tmp.exists() and tmp.resolve().is_relative_to(BASE.resolve())
    tmp.write_bytes(new_bytes)
    os.replace(tmp, p)
temporary_archive = BASE / (MAIN + '.updating')
assert not temporary_archive.exists() and temporary_archive.resolve().is_relative_to(BASE.resolve())
shutil.copy2(candidate, temporary_archive)
assert digest(temporary_archive) == digest(candidate)
os.replace(temporary_archive, ARCHIVE)

for folder in (SCREENSHOT, CANONICAL):
    after = file_map(folder)
    assert set(after) == set(before[str(folder)])
    assert all(after[n] == before[str(folder)][n] for n in after if n != README)
    assert after[README] == sha(new_bytes)
assert digest(ARCHIVE) == digest(candidate)
receipt = {'passed': True, 'created_utc': datetime.now(timezone.utc).isoformat(),
           'README_paths': [str(p) for p in paths], 'README_sha256': sha(new_bytes),
           'old_main_sha256': OLD_SHA, 'new_main_path': str(ARCHIVE),
           'new_main_sha256': digest(ARCHIVE), 'new_main_bytes': ARCHIVE.stat().st_size,
           'main_entry_count': 6, 'changed_main_entries': changed,
           'all_other_main_entries_bytewise_unchanged': True,
           'all_non_README_files_in_both_delivery_directories_unchanged': True,
           'backup': str(ROOT / 'backup'),
           'new_training_or_inference_run': False,
           'scope': 'Only README synchronized; previously validated model, code, PDF, score results and extraction code are unchanged.'}
(ROOT / 'evidence' / 'README_UPDATE_RECEIPT.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + '\n', 'utf-8')
print(json.dumps(receipt, ensure_ascii=False, indent=2))
