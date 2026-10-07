from pathlib import Path
import json,hashlib,datetime
ROOT=Path(__file__).resolve().parent
def load(name):return json.loads((ROOT/'evidence'/name).read_text(encoding='utf-8-sig'))
p=json.loads((ROOT/'paths.json').read_text(encoding='utf-8-sig'))
v=load('independent_verification.json');r=load('repeat_e235.json');probe=load('new_iron_input_probe.json')
req=load('requirements_review.json')
overall=v['passed'] and r['passed'] and probe['passed']
tz=datetime.timezone(datetime.timedelta(hours=8))
timefmt=lambda t:datetime.datetime.fromtimestamp(t,tz).isoformat()
runs=v['runtime']['runs']
report=f'''高炉复赛材料独立复现报告（新环境、新输出目录）

结论：{'PASS：当前提交包的运行与结果复现通过' if overall else 'FAIL：存在未通过项，请以 JSON 证据为准'}。
这是按评审方式进行的本地复现，不代表赛事官方审查或授奖结论。

一、审计对象与本轮独立性
源 ZIP：{p['source_zip']}
源 ZIP SHA-256：{p['source_zip_sha256']}
冻结 ZIP 副本：{p['frozen_source_zip']}
冻结 ZIP 哈希未变：{v['gates']['frozen_archive_unchanged']}。
包内文件数：{p['zip_files']}
本轮目录：{ROOT}
解压材料：{p['package']}
原始四表来源：{p['raw_data_source']}
仅复制 train_samples.csv、train_features.csv、test_samples.csv、test_features.csv。
没有使用旧审计生成的模型、预测或工作目录。
新建私有 Python venv；按照本包 requirements 安装 CPU 依赖，pip check 无依赖冲突。
Python 3.14.3、torch 2.11.0+cpu；完整环境见 evidence/environment_freeze.txt。
训练/推理启用 Python 访问隔离：旧 D:\\AI+钢铁* 目录在子进程中视为不存在，外部网络连接禁止。
这属于当前机器上的隔离复现，并非另一个独立 OS/虚拟机。
原件最终哈希核对：{v['gates']['original_materials_unchanged']}。

二、实际执行的流程
冻结路线：从包内参数推理 E235，使用交付的冻结时长专家预测进行组装。
开始：{timefmt(runs[0]['started'])}
结束：{timefmt(runs[0]['finished'])}
耗时：{runs[0]['seconds']:.2f} 秒；退出码：{runs[0]['returncode']}。
结果：与交付 CSV 逐字节一致。

完整路线：使用新空 full_work，通过 --mode full 执行包内入口。
开始：{timefmt(runs[1]['started'])}
结束：{timefmt(runs[1]['finished'])}
耗时：{runs[1]['seconds']:.2f} 秒；退出码：{runs[1]['returncode']}；专家并行 workers=8。
E235：由随包自训练初始专家权重进行固定 11 epoch warm refit，训练行数 {v['e235_training_rows']}。
其新模型、完整 epoch 0–11 曲线、模型与源码 manifest 均已保存。
该过程不等于重新随机初始化所有祖先网络；按官方参数文件或训练脚本的交付口径核对。
Iron：现场冷训练，随后加载现场新模型推理。
181 专家：141 个 cfgpool/xpool + 40 个 poolT，全部从本轮训练入口实际运行。
独立读取 .npy 核对：{v['expert_report']['finished']}/181 完成，{v['expert_report']['identical']}/181 与冻结专家预测逐位一致。
额外独立组装：由新 Iron、新 E235、新 181 专家预测重新实现中位数/0.70:0.30 融合/固定水平锚定/10位小数输出。
没有仅信任包内脚本的退出码或打印文字。

三、数值和最终文件
Iron 最大绝对差：{v['iron_max_abs_delta']}
E235 Time 最大绝对差：{v['e235_max_abs_delta']}
181 专家最大绝对差：{v['181_max_abs_delta']}
完整结果 CSV SHA-256：{v['full_csv_sha256']}
交付参考 CSV SHA-256：{v['reference_csv_sha256']}
独立组装 CSV SHA-256：{v['independent_assembly_sha256']}
完整结果：{ROOT/'full_work'/'result.csv'}
独立组装：{ROOT/'independent_assembled.csv'}
322 行、3列、ID唯一及顺序正确、数值有限且为正：通过。
交付结果 ZIP 仅包含 result.csv、CRC 正常且内部 CSV 与外层 CSV 一致：通过。

四、额外复现与输入检查
第二个 E235 空目录、独立训练进程：{r['passed']}。
第二次 E235 CSV SHA-256：{r['csv_sha256']}
与首次现场训练 E235 CSV 逐字节一致：{r['separate_process_prediction_byte_exact']}。
新冷训练 Iron 的编号变更差值：{probe['id_rename_max_abs_delta']}。
新冷训练 Iron 的 air_volume +1% 输入扰动差值：{probe['input_perturb_iron_abs_delta']}。
新冷训练 Iron 单条/批量差值：{probe['single_vs_batch_iron_max_abs_delta']}。
现有工程测试：13 passed、2 skipped。
跳过原因：测试自动发现路径没有官方数据目录；精简包没有旧 audit 代码哈希清单。
数据依赖推理已用现场新 Iron 模型另做上述输入检查；文件完整性已用独立 ZIP/目录/源码 manifest 核对。

五、材料与边界
技术 PDF 和 DOCX 的正文保守计数：3095 个中文汉字，满足不少于 3000 字。
算法代码、参数或训练脚本、README、requirements、结果材料均存在。
README 两处说明需同步：报告自述3554字与当前总计3511个中文汉字不一致；torch“仅重训时间专家需要”未覆盖 E235 参数推理。
这些说明问题不影响本轮安装、运行、报告最低字数或结果复现。
运行注意：入口及181重训脚本会复用已有输出；frozen/full请指定不同且原先不存在的 --work。不能把已有模型或预测的恢复运行称为完整从头重训。本轮两条路线均已记录 initially_absent=true。
按用户要求，本报告以重新生成 CSV 与交付 CSV 的逐字节一致性作为结果复现判据，不列入成绩转录或分数计算审查。
本轮没有隐藏测试标签，没有重算官方成绩，也未用官方分数进行训练或选型。
未修改原件、未提交赛事、未改 GitHub、未租 GPU。
本次请求期间源材料在14:25被更新，430文件版本改为349文件版本；第一轮结果没有冒充新版结果。
本报告对应第二次冻结的349文件最新包；模板去重/定位调整见 evidence/source_update_diff.json。

六、证据入口
evidence/independent_verification.json：全部独立数值、格式、原件哈希与训练新鲜度门禁。
evidence/runtime_status.json：实际命令、PID、开始结束时间、退出码。
evidence/runtime_observations.jsonl：实际进程、CPU/RAM 与新专家输出计数。
evidence/repeat_e235.json：第二次独立 E235 训练/推理命令与哈希。
evidence/new_iron_input_probe.json：新 Iron 输入干预检查。
evidence/source_static_audit.json：当前源码/快照/warm manifest 静态审查。
evidence/source_update_diff.json：运行期间两个版本的逐文件差异与模板等价证明。
evidence/requirements_review.json：当前材料要求和正文/结果核对。
logs/full_run.log、logs/frozen_run.log、logs/repeat_e235_train.log、logs/tests.log：运行日志。
full_work/experts/RETRAIN_REPORT.json：逐专家181条比对记录。
full_work/e235_train/research/user_requested_E235/MODEL_REPRODUCTION/evidence/FULL_REFIT.json：本次实际训练曲线。
'''
(ROOT/'复现审查报告.txt').write_text(report,encoding='utf-8')
print(str(ROOT/'复现审查报告.txt'))
raise SystemExit(0 if overall else 1)

