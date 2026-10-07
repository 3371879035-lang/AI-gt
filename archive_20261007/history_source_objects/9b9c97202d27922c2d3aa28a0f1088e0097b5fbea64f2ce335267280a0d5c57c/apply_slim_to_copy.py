from pathlib import Path
import json,hashlib,shutil,zipfile,importlib.util,time
BASE=Path(r'D:\AI+钢铁5\材料精简_20261007')
S=json.loads((BASE/'ACTIVE_SLIM_RUN.json').read_text(encoding='utf-8'))
ROOT=Path(S['root']);PKG=Path(S['package']).resolve();CODE=Path(S['code'])
PLAN=json.loads((BASE/'dependency_slim_plan.json').read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def safe(rel):
    p=(PKG/rel).resolve()
    assert p.is_relative_to(PKG) and p!=PKG, str(p)
    return p
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def inventory():return {f.relative_to(PKG).as_posix():{'sha256':sha(f),'size':f.stat().st_size} for f in PKG.rglob('*') if f.is_file()}
before=inventory();assert before==S['original_files']
assert sha(S['original_zip'])==S['original_sha256']==sha(S['backup_zip'])
# Preflight every mutation before deleting anything.
for e in PLAN['delete_files']:assert sha(safe(e['relative_path']))==e['sha256']
for e in PLAN['manifest_updates']:
    assert sha(safe(e['relative_path']))==e['original_sha256']
    assert sha(e['replacement_file'])==e['replacement_sha256']
spec=importlib.util.spec_from_file_location('compact_verify',BASE/'verify_compact_parent_metadata.py')
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
compact_checks=[]
for e in PLAN['metadata_updates']:
    original=safe(e['relative_path'])
    assert sha(original)==e['original_sha256'] and sha(e['replacement_file'])==e['replacement_sha256']
    raw=json.loads(original.read_text(encoding='utf-8'));new=json.loads(Path(e['replacement_file']).read_text(encoding='utf-8'))
    assert mod.expand(new)==raw and mod.reader_projection(new)==mod.reader_projection(raw)
    compact_checks.append({'relative_path':e['relative_path'],'lossless_expansion':True,'current_reader_values_equal':True})
for e in PLAN['delete_files']:safe(e['relative_path']).unlink()
for rel in PLAN['delete_empty_directories']:safe(rel).rmdir()
for e in PLAN['manifest_updates']:shutil.copyfile(e['replacement_file'],safe(e['relative_path']))
for e in PLAN['metadata_updates']:shutil.copyfile(e['replacement_file'],safe(e['relative_path']))
# Retire historical candidates from the deployment selector. Current candidate stays exact.
kit=CODE/'e235_warm_expert'
selection=json.loads((kit/'FROZEN_SELECTION.json').read_text(encoding='utf-8'))
first=json.loads(json.dumps(selection['candidates'][0]))
retired=len(selection['candidates'])-1
selection['candidates']=[first]
selection['submission_scope']='Current E235 deployment only; historical candidates are retained in the original archived package.'
save(kit/'FROZEN_SELECTION.json',selection)
assert json.loads((kit/'FROZEN_SELECTION.json').read_text(encoding='utf-8'))['candidates'][0]==first
# Old five-candidate mains become explicit aliases of the supported E235 inference command.
wrapper='"""Compatibility entry for the current E235 parameter inference. See --help."""\nfrom run_requested_e235 import main\nif __name__ == "__main__":\n    main()\n'
(kit/'run.py').write_text(wrapper,encoding='utf-8')
helper=(kit/'base_inference.py').read_text(encoding='utf-8')
head=helper.split('def main():',1)[0]
assert 'def predict_member(' in head
(kit/'base_inference.py').write_text(head+'def main():\n    from run_requested_e235 import main as run_current\n    run_current()\n\nif __name__ == "__main__":\n    main()\n',encoding='utf-8')
# No dangling historical selection checkpoint list.
wm=CODE/'e235_warm_expert_train/research/data/warm_experts/dev0/manifest.json'
warm=json.loads(wm.read_text(encoding='utf-8'));warm.pop('selection',None)
warm['submission_scope']='Only refit entries required by the delivered full-training entry; historical selection manifests are archived outside the submission.'
save(wm,warm)
# Keep a self-contained decoder for compressed provenance.
shutil.copyfile(BASE/'verify_compact_parent_metadata.py',CODE/'validate/verify_compact_parent_metadata.py')
# Refresh hash bindings for the selector and two compatibility wrappers.
for name in ('E235_ARTIFACT_MANIFEST.json','PARAMETER_MANIFEST.json'):
    f=kit/name;m=json.loads(f.read_text(encoding='utf-8'))
    # Retire the original stale README.txt entry (file is absent) and bind the actual dependency file.
    if name=='PARAMETER_MANIFEST.json':
        if 'README.txt' in m and not (kit/'README.txt').exists():m.pop('README.txt')
        if 'requirements.txt' in m:m['requirements.txt']=sha(kit/'requirements.txt')
    for key in ('FROZEN_SELECTION.json','run.py','base_inference.py'):
        if key in m:m[key]=sha(kit/key)
    save(f,m)
    assert all((kit/key).is_file() and sha(kit/key)==h for key,h in m.items())
# README scope/dependencies only; result and technical report are untouched.
readme=PKG/'AIC-2026-53177580-README.md';text=readme.read_text(encoding='utf-8')
text=text.replace('torch==2.11.0\x60 仅在【从零重训时间专家】时需要；仅为复现最高分结果时，除 numpy 外无需其它依赖。',
                  'torch==2.11.0\x60 用于 E235 参数推理及时间专家重训。仅运行冻结预测组装脚本时只需 numpy；端到端推理和 full 重训请安装完整 requirements。')
text=text.replace('### 1) 复现排行榜最高分结果（约 0.3 秒，无需官方数据）','### 1) 冻结预测组装核对（约 0.3 秒，无需官方数据）')
text=text.replace('> 说明：\x60run.py\x60 与重训脚本拒绝覆盖已存在的输出目录，请使用不存在的目录名。',
                  '> 说明：端到端入口可能复用已有工作目录中的模型或预测。完整重训请为每条路线指定不同且原先不存在的 --work 目录；不要把恢复运行当成首次重训。')
text=text.replace('### 5) E235 暖专家从零重训','### 5) E235 暖专家重训（随包自训练初始权重上的固定轮次 refit）')
text+='\n## 七、精简包范围与两种复核材料\n\n本包保留当前提交版本的算法源码、Iron/E235/T2真实参数及预处理对象、181时间专家的可复现训练脚本、必要训练前置、核心来源证据和结果文件。\n\n181时间专家的 npz/npy 是预测缓存和验收参照，不能作为181份模型权重。默认 --mode frozen 使用 E235 参数推理与专家冻结预测组装；--mode full 在新工作目录实际重训 Iron、181专家，并对 E235 做固定11轮暖启动 refit。\n\n已移除未参与当前版本的历史权重、其他折暖启动清单和冗余过程记录。旧多候选入口 run.py/base_inference.py 已统一为 run_requested_e235.py 的当前版本推理别名，使用 --kit、--data、--out 参数，不再生成历史候选。\n\n三份 parents_w07 metadata 使用 _boundary_index_sets 对重复索引数组做无损去重；当前训练直接读取的字段保持原值与原类型。validate/verify_compact_parent_metadata.py 可展开恢复完整来源结构，所有训练/校准追踪和源码哈希仍保留。完整历史包在提交材料目录之外归档，不属于复现依赖。\n'
readme.write_text(text,encoding='utf-8',newline='')
after=inventory()
params=[k for k in after if Path(k).suffix in ('.pt','.joblib')]
assert all(after[k]==before[k] for k in params)
protected=['AIC-2026-53177580-结果文档/result.csv','AIC-2026-53177580-结果文档/求放过_bf_tap_predict_round2.zip',
           'AIC-2026-53177580-技术方案.pdf','AIC-2026-53177580-技术方案.docx','AIC-2026-53177580-requirements.txt']
assert all(after[k]==before[k] for k in protected)
for d in sorted((p for p in PKG.rglob('*') if p.is_dir()),key=lambda p:len(p.parts),reverse=True):
    assert d.resolve().is_relative_to(PKG)
    if not any(d.iterdir()):d.rmdir()
zdir=ROOT/'package_zip';zdir.mkdir(exist_ok=False);dest=zdir/Path(S['original_zip']).name
with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as z:
    for f in sorted(PKG.rglob('*')):
        if f.is_file():z.write(f,f.relative_to(PKG.parent).as_posix())
with zipfile.ZipFile(dest) as z:
    assert z.testzip() is None and len(z.infolist())==len(after)
report={'original_file_count':len(before),'slim_file_count':len(after),'deleted_files':[k for k in before if k not in after],
        'modified_files':[k for k in after if k in before and after[k]!=before[k]],'added_files':[k for k in after if k not in before],
        'raw_before':sum(v['size'] for v in before.values()),'raw_after':sum(v['size'] for v in after.values()),
        'zip_before':Path(S['original_zip']).stat().st_size,'zip_after':dest.stat().st_size,'slim_zip':str(dest),'slim_zip_sha256':sha(dest),
        'kept_parameter_files':len(params),'kept_parameter_hashes_unchanged':True,'protected_result_report_requirements_unchanged':True,
        'compact_checks':compact_checks,'retired_historical_candidates':retired,'current_candidate_exactly_unchanged':True,
        'validation_status':'NOT_RUN','deployment_status':'NOT_PROMOTED'}
save(ROOT/'evidence/slim_changes.json',report)
save(ROOT/'evidence/candidate_manifest.json',after)
save(ROOT/'evidence/source_before.json',{dest.name:{'sha256':sha(dest),'size':dest.stat().st_size}})
oldpaths=json.loads(Path(r'D:\AI+钢铁5\评审复现_最新包全重训_20261007_143700_12f52c'+'/paths.json').read_text(encoding='utf-8-sig'))
paths={'source_zip':str(dest),'source_zip_sha256':sha(dest),'frozen_source_zip':str(dest),'zip_files':len(after),
       'package':str(PKG),'code':str(CODE),'python':str(Path(r'D:\AI+钢铁5\评审复现_最新包全重训_20261007_143700_12f52c')/'venv/Scripts/python.exe'),
       'data_hashes':oldpaths['data_hashes'],'original_package':S['original_package'],'original_zip':S['original_zip'],'original_sha256':S['original_sha256']}
save(ROOT/'paths.json',paths)
print(json.dumps({k:v for k,v in report.items() if not isinstance(v,list)},ensure_ascii=False))

