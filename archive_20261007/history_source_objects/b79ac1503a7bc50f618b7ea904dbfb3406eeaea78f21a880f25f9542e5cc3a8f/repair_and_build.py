from pathlib import Path, PurePosixPath
from datetime import datetime, timezone
import hashlib, io, json, os, shutil, zipfile

ROOT = Path(__file__).resolve().parent
BASE = Path(r'D:\AI+钢铁5\复赛提交文档')
TEAM = 'AIC-2026-53177580-求放过-复赛-张一涵'
README = 'AIC-2026-53177580-README.md'
CODE = 'AIC-2026-53177580-算法代码'
MODELS = 'AIC-2026-53177580-模型文件与运行环境'
RESULTS = 'AIC-2026-53177580-赛题结果文档'
PARAM = 'AIC-2026-53177580-训练好的模型参数文件.zip'
SOURCE = 'AIC-2026-53177580-可复现训练脚本及推理代码.zip'
OLD_MAIN = BASE / 'AIC-2026-53177580-求放过-复赛-作品材料.zip'
USER = BASE / 'AIC-2026-53177580-求放过-复赛-作品材料' / TEAM
DEST_BASE = Path(r'D:\AI+钢铁5\最终交付_20261007')
DEST = DEST_BASE / TEAM
NEW_NAME = 'AIC-2026-53177580-作品材料.zip'
NEW_ZIP = BASE / NEW_NAME
EXPECTED_MAIN = 'f1cde72c789cf55bfdb468aa4ee504cb03706c6842f7f0c29866aa8416a9c093'
EXPECTED_CSV = 'bab16175ba0dc8e921c55b65537e17e66aaf0c144f77b51f935f4cab51c0eb28'
EXPECTED_RESULT = 'a0ce055e2491d85ee1b7bc9029e36401bda9f284b4ee566b9a651da2c1deca1c'
EXPECTED_ARCHIVES = {PARAM:'42b5670be68822103e5cb8b546444c295e79d46d9a09acff24192071abd16ab8',
                     SOURCE:'e9064a55c1a78255a9b9ffc063b6e25b31079253bdfcf622cb7bbf26228ec7c2'}
sha = lambda data: hashlib.sha256(data).hexdigest()

def extended(p):
    absolute = str(Path(p).resolve())
    return absolute if absolute.startswith('\\\\?\\') else '\\\\?\\' + absolute

def write_new(path, data):
    assert path.resolve().is_relative_to(Path(r'D:\AI+钢铁5').resolve())
    os.makedirs(extended(path.parent), exist_ok=True)
    with open(extended(path), 'xb') as f:
        f.write(data)

def entries(z):
    assert z.testzip() is None
    names = [n for n in z.namelist() if not n.endswith('/')]
    assert len(names) == len(set(names))
    for n in names:
        p = PurePosixPath(n)
        assert p.parts[0] == TEAM and not p.is_absolute() and '..' not in p.parts and ':' not in n and '\\' not in n
    return {n.removeprefix(TEAM + '/'):z.read(n) for n in names}

assert sha(OLD_MAIN.read_bytes()) == EXPECTED_MAIN
assert not DEST_BASE.exists() and not NEW_ZIP.exists(), 'New output paths must be unused.'
shutil.copy2(OLD_MAIN, ROOT / 'backup' / OLD_MAIN.name)
with zipfile.ZipFile(OLD_MAIN) as z:
    outer = entries(z)
assert len(outer) == 6
original = outer[README].decode('utf-8-sig')
combined = {}
diagnosis = []
for name in (PARAM, SOURCE):
    assert sha(outer[name]) == EXPECTED_ARCHIVES[name]
    assert sha((USER / name).read_bytes()) == EXPECTED_ARCHIVES[name]
    with zipfile.ZipFile(io.BytesIO(outer[name])) as z:
        members = entries(z)
    assert not set(combined) & set(members)
    combined.update(members)
    default_dir = USER / name.removesuffix('.zip')
    existing = []; missing = []; different = []
    for rel, data in members.items():
        target = default_dir / rel
        if target.is_file():
            existing.append(rel)
            if target.read_bytes() != data:
                different.append(rel)
        else:
            missing.append({'member':rel,'path':str(target), 'actual_path_chars':len(str(target)),
                            'path_chars_if_team_root_added':len(str(default_dir / TEAM / rel)),
                            'sha256':sha(data)})
    assert not different, 'Do not replace user-modified extracted files.'
    diagnosis.append({'archive':name,'archive_crc_passed':True,'member_count':len(members),
                      'existing_count':len(existing),'missing_count':len(missing),'missing':missing,
                      'max_actual_path_chars':max(len(str(default_dir / n)) for n in members),
                      'max_original_zip_entry_target_chars':max(len(str(default_dir / TEAM / n)) for n in members)})
    # Fill only absent files. Keep every previously extracted file unchanged.
    for item in missing:
        write_new(Path(item['path']), members[item['member']])
    assert all((default_dir / n).read_bytes() == data for n,data in members.items())
assert len(combined) == 369
assert sum(Path(n).suffix.lower() in ('.pt','.joblib') for n in combined) == 229
assert sum(n.startswith(MODELS+'/time/weights/') and n.endswith('.pt') for n in combined) == 181
(ROOT / 'evidence' / 'EXTRACTION_DIAGNOSIS.json').write_text(json.dumps({
    'source_main_sha256':EXPECTED_MAIN,'archives':diagnosis,
    'all_missing_files_restored':True,'only_absent_files_written':True,
    'cause_assessment':'Deep path lengths and an extra default extraction directory are consistent with legacy Windows path limits. Original Explorer error code was not available; archive CRC and hashes are valid.',
    'created_utc':datetime.now(timezone.utc).isoformat()},ensure_ascii=False,indent=2)+'\n','utf-8')

# A directly runnable edition: all model and code paths are pre-merged. The
# classification ZIPs are preserved as optional records, rather than inputs.
intro, rest = original.split('## 一、目录结构与首次使用', 1)
_, rest = rest.split('## 二、运行环境与依赖安装', 1)
technical, _ = rest.split('## 八、主包内部的两个分类ZIP', 1)
section_one = r'''## 一、评审直读版目录与首次使用

本目录为评审直读版，完整代码和模型参数已按原有相对路径合并展开；解压 `AIC-2026-53177580-作品材料.zip` 一次后即可安装依赖并执行训练或参数推理，**不需要再解压两个分类ZIP**。作品根目录统一命名为 `AIC-2026-53177580-求放过-复赛-张一涵`。

```text
AIC-2026-53177580-求放过-复赛-张一涵/
├─ AIC-2026-53177580-算法代码/
├─ AIC-2026-53177580-模型文件与运行环境/
├─ AIC-2026-53177580-赛题结果文档/
│  ├─ 求放过_bf_tap_predict_round2.zip
│  └─ result.csv
├─ AIC-2026-53177580-README.md
├─ AIC-2026-53177580-技术方案.pdf
├─ AIC-2026-53177580-训练好的模型参数文件.zip       同一参数的分类归档，运行无需解压
└─ AIC-2026-53177580-可复现训练脚本及推理代码.zip   同一源码的分类归档，运行无需解压
```

两个分类ZIP仍分别保存已训练参数和可复现训练及推理代码，供材料分类与来源核对；它们与展开目录对应同一套文件。可运行工程是根目录的“算法代码”和“模型文件与运行环境”两个展开目录，不应把参数与代码分别解压到两个独立分类文件夹后从其中一个运行。

所有安装、训练和推理命令均从本队伍根目录执行。每个独立命令示例应重新从此目录开始，不继承前一个示例的 `cd` 状态。依赖清单位于 `AIC-2026-53177580-模型文件与运行环境/AIC-2026-53177580-requirements.txt`。

Windows使用建议：解压到较短的路径，例如 `D:\评审\` 或本队交付的 `D:\AI+钢铁5\最终交付_20261007\`。保留队伍根目录名称；避免在外面再套多层同名文件夹。本版采用较短ZIP文件名，也减少默认解压目标的长度。

技术报告保持原技术版本，其中介绍的原归档形式需要首次合并两个内部ZIP；本直读版已完成这一步，后续训练、推理与验收命令不变。本版只交付PDF，不含Word、TeX或编译辅助文件。

'''
section_eight = r'''## 八、两类材料同时交付

本版直接提供完整展开的代码、模型参数、依赖、技术PDF、README和原赛题结果，并保留同一材料的两个分类ZIP。两个分类ZIP不是另一套模型或候选，也不是展开工程运行时的必需输入。

| 分类ZIP | 内容与边界 |
|---|---|
| `AIC-2026-53177580-训练好的模型参数文件.zip` | 原48个 `.pt` / `.joblib` 参数或拟合对象与181个时长专家 `.pt`，合计229个；包含必要的本队初始化、预处理与父对象及加载清单。预测缓存不算模型参数。 |
| `AIC-2026-53177580-可复现训练脚本及推理代码.zip` | 数据读取、特征构建、实际训练、参数加载、推理及校验源码、requirements、配置和明确分类的必要训练辅助材料；不包含 `.pt` / `.joblib` 参数。 |

E235、Iron和181个时长专家的参数与训练入口按第七节逐组件对应表提供；E235使用随包本队自训练初始化固定11轮refit。需要另行重建工程时，两分类ZIP必须按同一原相对路径合并；不要只运行其中一个单独解压的分类目录。

可上传本队伍根文件夹并提交网盘文件夹分享链接，也可上传本版完整 `AIC-2026-53177580-作品材料.zip` 供评审一次解压。原评分结果ZIP仍保留原字节，不把作品材料总ZIP作为评分结果文件使用。

本直读版的模型参数、训练代码、两个分类ZIP、技术PDF、原结果CSV及原评分ZIP均与已验收版本逐字节一致，仅README增加直读版与路径说明。解压完成后应有369个代码/模型/依赖及必要辅助文件；最终CSV应为322行，SHA-256为 `bab16175ba0dc8e921c55b65537e17e66aaf0c144f77b51f935f4cab51c0eb28`。
'''
readme = (intro+section_one+'## 二、运行环境与依赖安装'+technical+section_eight).encode('utf-8')
delivery = {**outer,**combined}
delivery[README] = readme
assert len(delivery) == 375
assert sha(delivery[RESULTS+'/result.csv']) == EXPECTED_CSV
assert sha(delivery[RESULTS+'/求放过_bf_tap_predict_round2.zip']) == EXPECTED_RESULT
assert not any(Path(n).suffix.lower() in ('.doc','.docx','.tex') for n in delivery)
for rel, data in delivery.items():
    write_new(DEST/rel, data)
assert all((DEST/n).read_bytes() == data for n,data in delivery.items())
# The shortened outer filename keeps even a default extraction in the user's
# submission folder below legacy Windows file and directory path limits.
windows_default = BASE / Path(NEW_NAME).stem
max_default_file = max(len(str(windows_default / TEAM / rel)) for rel in delivery)
max_default_dir = max(len(str((windows_default / TEAM / rel).parent)) for rel in delivery)
assert max_default_file < 260 and max_default_dir < 248
with zipfile.ZipFile(NEW_ZIP,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
    for rel,data in sorted(delivery.items()):
        z.writestr(TEAM+'/'+rel,data,compress_type=zipfile.ZIP_STORED if rel.endswith('.zip') else zipfile.ZIP_DEFLATED)
with zipfile.ZipFile(NEW_ZIP) as z:
    output = entries(z)
assert output == delivery
manifest = {rel:sha(data) for rel,data in delivery.items()}
receipt = {'passed':True,'new_zip':str(NEW_ZIP),'new_zip_sha256':sha(NEW_ZIP.read_bytes()),
           'new_zip_bytes':NEW_ZIP.stat().st_size,'delivery_folder':str(DEST),'files':len(delivery),
           'code_model_files':369,'parameter_or_preprocessor_files':229,'final_time_parameters':181,
           'repaired_missing_counts':{r['archive']:r['missing_count'] for r in diagnosis},
           'all_non_README_materials_bytewise_unchanged':True,
           'original_result_csv_sha256':EXPECTED_CSV,'original_result_zip_sha256':EXPECTED_RESULT,
           'max_default_windows_extract_file_path_chars':max_default_file,
           'max_default_windows_extract_directory_path_chars':max_default_dir,
           'max_ready_folder_path_chars':max(len(str(DEST/rel)) for rel in delivery),
           'README_sha256':sha(readme),'file_manifest':manifest,
           'created_utc':datetime.now(timezone.utc).isoformat()}
(ROOT/'evidence'/'DIRECT_DELIVERY_RECEIPT.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n','utf-8')
print(json.dumps({k:v for k,v in receipt.items() if k!='file_manifest'},ensure_ascii=False,indent=2))
