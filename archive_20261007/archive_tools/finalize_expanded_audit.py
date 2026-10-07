import collections, hashlib, json
from datetime import datetime
from pathlib import Path
ROOT=Path(Path('D:/钢铁归档_20261007/CURRENT_SUBMISSION_AUDIT.txt').read_text(encoding='utf-8'))
def read(name): return json.loads((ROOT/'evidence'/name).read_text(encoding='utf-8'))
setup=read('SETUP.json'); weights=read('weights_verification.json'); full=read('full_verification.json'); materials=read('MATERIALS_CHECK.json'); version=read('DATA_VERSION_RESOLUTION.json')
experts=json.loads((ROOT/'full_output/experts/RETRAIN_REPORT.json').read_text(encoding='utf-8'))
original=Path(setup['source']); changed=[]
for rel,item in setup['file_manifest'].items():
    p=original/rel
    if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=item['sha256']: changed.append(rel)
events=collections.Counter(json.loads(line)['event'] for line in (ROOT/'evidence/isolation_events.jsonl').read_text(encoding='utf-8').splitlines())
assert not changed and weights['passed'] and full['passed'] and materials['passed'] and version['all_equal'] and experts['all_identical'] and experts['finished']==181
denied={k:v for k,v in events.items() if k.startswith(('denied_', 'absent_external_'))}
proof={'completed_at':datetime.now().astimezone().isoformat(),'source':str(original),'classification_zip_files_read':False,'expanded_files_verified':373,'original_files_unchanged':not changed,'materials_check_passed':True,'weights_inference_passed':True,'full_documented_training_passed':True,'time_experts_retrained':181,'expert_prediction_arrays_identical':181,'csv_sha256':full['csv_sha256'],'rows':322,'data_version':'synthetic_round2_v2','input_csvs_match_distributed_v2_bytes':True,'cached_training_input_matches_2754_actual_training_rows':True,'python_audit_guard_events':dict(events),'denied_external_or_network_access_events':denied,'training_boundary':'Iron and 181 Time experts trained anew; E235 refit from supplied team-trained initialization for 11 epochs. Not rebuilding all historical ancestors from random initialization.','environment_boundary':'Independent new copies and new output directories, existing matching D:/python runtime. Dependencies verified, not freshly installed. Python access guards, not OS/container isolation.','compliance_conclusion':'Required material components and result format pass for supplied synthetic round2 v2; reproduction passes without the two classification ZIPs. No test labels, external dataset, commercial online inference or manual per-ID output lookup observed in audited final training/inference. This is an engineering audit, not organizer authorization or exhaustive historical-ancestor provenance certification.','batch_calibration':'Observed whole-batch prediction mean calibration, openly documented. Distributed V2 README removes original raw time-series joins and states anonymous IDs/row order are not chronological. This is a batch predictor and must not be described as independent online single-row prediction.','minor_documentation_notes':['PDF describes the archive classification layout; expanded-layout README explicitly explains direct operation without extracting the two ZIPs.','Requirements comment understates Torch inference need; pinned Torch is included and README correctly requires it. No installation/command failure observed.']}
(ROOT/'AUDIT_FINAL.json').write_text(json.dumps(proof,ensure_ascii=False,indent=2),encoding='utf-8')
text=f'''展开目录独立复核结论
完成时间：{proof['completed_at']}
检查对象：{original}

结论：不读取、不解压“训练好的模型参数文件.zip”和“可复现训练脚本及推理代码.zip”，仅使用展开的算法代码、模型文件与运行环境、README、技术方案PDF和赛题结果文档，材料必需项齐全，参数推理和按文档完整重训均通过。

实际执行结果
1. 参数加载重新推理：{weights['seconds']:.2f}秒，322行，与原提交CSV逐字节一致。该审计副本中预测缓存、参考CSV/NPY/NPZ及结果ZIP已经移除；数据目录只含两张test输入表。
2. 按文档重训：{full['seconds']:.2f}秒，Iron重新训练，E235使用随包自训练初始化进行固定11轮refit，181个时长专家全部重新训练。181/181专家预测数组完全一致，最终CSV逐字节一致。
3. 结果CSV SHA256：{full['csv_sha256']}
4. 结果格式：322行、三个指定字段、编号顺序正确、无重复、预测有限且为正；赛题结果ZIP仅包含result.csv且CRC通过。
5. 参数文件：229个.pt/.joblib拟合对象与参数文件；181个最终Time参数的manifest全部通过。E235训练脚本和自训练初始化均随展开目录提供。
6. 技术报告：PDF共4页，提取到4772个中文字符；页面已渲染检查，符合不少于3000字要求。
7. 工程测试：14 passed / 1 skipped。跳过项为精简包没有历史CODE_HASHES.json，不是推理或重训失败；实际模型行为测试已执行。
8. 原目录373个文件复核后SHA256均未改变。没有修改结果文件、模型、代码或报告。

数据版本和使用边界
实际训练/测试四张CSV，与本地复赛训练包和复赛V2测试包中对应文件逐字节一致。V2数据包README明确：synthetic_round2_v2为样本级合成数据，匿名编号与行序不代表时间，不再需要初赛小时炉况/变料/历史实绩表连接。因此官网原始七表时间连接流程不能直接作为本V2输入格式要求。
训练缓存的2754行X/y/ID与实际训练表一致；测试表没有两列真实标签，训练/测试ID不重叠。本次没有发现测试标签读取、外部数据集、收费在线推理或按测试ID人工查表给答案。
代码中的整批均值校准确有跨样本依赖：只改一个样本的输入，其余321个最终时长均平移约0.008218分钟，原始E235预测不变。这是公开写明的批量预测后处理，不应将该提交模型描述为完全独立的在线单样本预测器；本V2数据包没有时序过滤要求。本核查不能代替主办方最终裁定，也没有从随机初始化重建所有历史祖先权重的来源。

环境与重训范围
本次使用三个独立新副本、全新输出目录，以及已安装并与requirements匹配的D:/python运行环境；没有重新安装一个全新依赖环境。参数推理阶段禁止训练，隔离采用Python审计钩子，不能称为操作系统/容器级物理隔离。
“full”按当前README定义包含E235暖启动refit，不表示删除本队全部祖先初始化后从随机权重重训历史链；这一点已在原README和报告说明。

轻微文档问题
PDF保留分类压缩包的交付说明，而最新README同时明确展开版可以直接运行；requirements中一条Torch注释过窄，但实际依赖已列出、README解释正确。这两项未导致复现缺件或执行失败。

复核证据：同目录AUDIT_FINAL.json，以及evidence、weights_output和full_output。
'''
(ROOT/'核查结论.txt').write_text(text,encoding='utf-8')
print(json.dumps({k:proof[k] for k in ['original_files_unchanged','weights_inference_passed','full_documented_training_passed','expert_prediction_arrays_identical','csv_sha256','denied_external_or_network_access_events']},ensure_ascii=False,indent=2))
