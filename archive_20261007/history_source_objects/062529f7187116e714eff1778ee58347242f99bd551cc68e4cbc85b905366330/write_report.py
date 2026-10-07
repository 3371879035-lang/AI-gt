from pathlib import Path
import datetime,json
A=Path(__file__).resolve().parent
r=json.loads((A/'evidence/ACTUAL_REPRODUCTION.json').read_text('utf-8'))
execs=json.loads((A/'evidence/prepared_executions.json').read_text('utf-8'))
times={x['name']:x['seconds'] for x in execs}
probes=json.loads((A/'evidence/INPUT_PROBES.json').read_text('utf-8'))
ids=json.loads((A/'evidence/ID_INDEPENDENCE.json').read_text('utf-8'))
source=json.loads((A/'evidence/source_review.json').read_text('utf-8'))
assert r['source_unchanged'] and r['rows']==322 and r['finite_positive']
text=f'''# 复赛作品独立冷复现记录

完成时间：{datetime.datetime.now().isoformat(timespec='seconds')}（本机 Asia/Shanghai）。这是按评审方式进行的本地审计，不是组委会认证或官方评分。

结论：**提交预测可以逐字节复现；Iron 和 181 个 Time 专家可以在空目录重训；E235 训练入口存在包外依赖，整链从零训练未通过。**

## 本次对象与隔离条件

- 作品 ZIP SHA-256：`{r['source_zip_sha256']}`；427 个文件。
- 新审计目录：`{A}`。
- 新建独立 venv，根据随包 requirements 重新安装依赖；不加载用户 site-packages。依赖安装阶段可以联网，实际训练/推理禁止网络。
- 新解压材料，仅复制官方四个原始 CSV 到新 data 目录，训练和推理输出在运行前不存在。
- 审计侧 guard 禁止读取新审计目录以外的旧钢铁工作目录。未修补被测算法或删除/移动旧目录。
- 原始作品 ZIP 和原始文件夹运行前后逐文件哈希核对：**{'全部未改动' if r['source_unchanged'] else '发现变化'}**。
- 运行环境：Python 3.14.3；版本及实际命令行保存在证据 JSON，Torch 为 CPU 版本。

## 实跑结果

| 范围 | 结果 | 证据 |
|---|---|---|
| 加载随包参数，冷推理并组装 | PASS，{times['frozen_inference']:.2f} 秒，CSV 逐字节相同 | frozen_inference/result.csv |
| 第二个新进程、新输出目录重放 | PASS，{probes['repeat_in_fresh_process']['seconds']:.2f} 秒，CSV 哈希相同 | evidence/INPUT_PROBES.json |
| Iron 从官方训练表冷训练，再加载新模型推理 | PASS，{times['iron_cold']:.2f} 秒，Iron 322 行完全相同 | iron_cold_model、iron_cold_output |
| 181 个 Time 专家从训练表重训（8 并发） | PASS，{r['experts_cold']['seconds_total']:.1f} 秒，finished=181、identical=181、max abs diff=0 | experts_cold/RETRAIN_REPORT.json |
| 新 Iron + 新 181 专家 + 随包 E235 权重实际推理后组装 | PASS，最终 CSV 逐字节相同 | mixed_reconstruction/result.csv |
| E235 warm refit 训练入口 | BLOCKED，在任何 epoch 开始前访问旧研究源码 | logs/e235_cold_prepared_1.log |
| 整个祖先模型链从随机初始化全部重建 | 未实现/未验证，不能把上述部分重训当作全部从零 | evidence/source_review.json |

最终 CSV SHA-256：`{r['reference_csv_sha256']}`。

这里没有隐藏测试标签，无法独立计算 WMAPE 或验证文档中声明的官方分数。CSV 与已提交文件一致，只证明预测复现，不等同于本地重新评出官方成绩。

## E235 阻塞的具体原因

`e235_warm_expert_train/research/export_requested_e235.py` 第 128–129 行实际读取 job 中的 `source_directory`：

`D:\\AI+钢铁2\\research\\20261002_until22\\snapshots\\19c608ff0c59b37bfb9b\\warm_sharpness.py`

本次实际异常为 `COLD_AUDIT_EXTERNAL_STEEL_PATH_DENIED`。在没有旧目录的评审机上，该文件同样无法从提交包取得。job 还要求 `experiment_worker.py`，提交子包未包含对应原始快照；不能简单替换为现有 baseline 路径，因为原始源码哈希也不同。

同入口第 102–107 行还会直接读取 warm manifest 中的绝对 checkpoint_path 和 metadata_path。这些路径也需要按包内文件重定位并验证哈希。

此外，它使用三折行外教师预测和随包已训练 warm 初始化，即使修好移植问题，准确范围仍是“冻结父代和已有初始化上的 E235 warm refit”。若要承诺所有参数从随机初始化重建，还需提供各祖先的训练入口及完整来源。

## 校验范围必须修正

1. `reproduce_end_to_end.py --mode retrain` 只重训 181 个专家，Iron/E235 仍加载随包权重。它没有调用新 E235 train。
2. `validate/verify_full_scratch.py` 第 27 行直接读取冻结 E235 预测列，因此它通过不代表 E235 已训练。
3. 批量专家脚本会复用已存在的 `.npy`，并且失败后不必返回非零退出码。本次保证使用空目录，并独立核对 finished/identical 全部为 181。
4. 本次所有从零失败均保留；初次审计环境禁止用户 site-packages 时缺 numpy，属于审计环境准备问题。之后在独立 venv 安装完整依赖并通过 pip check 后，重新实际运行，以 prepared_execution 记录为本次正式证据。

## 输入边界与材料检查

- E235 推理修改单个 air_volume 后输出发生变化，说明该通路实际使用测试特征；该检查不把冻结中位数缓存宣称为参数模型。
- 全部 322 个测试 ID 改名，E235 数值预测逐位不变，输出保留新 ID；未观察到 E235 使用 sample_id 查冻结答案。
- 给测试表加入模拟目标列时，程序以 `Test target fields forbidden` 拒绝；未使用真实测试标签。
- 随包测试：13 passed、2 skipped。跳过项为默认位置未找到官方数据，以及精简包无旧审计代码清单；核心推理另有独立实跑验证。
- 按附带要求 PDF 核对：根命名、技术方案、代码、模型及结果类型存在；322×3、ID 顺序、有限正值和结果 ZIP 单一 result.csv 通过。PDF 子目录为参考示例，不能按字面差异判违规。
- README 目录示意仍显示旧根名；181 专家家族计数说明有旧值；LEVEL 可核对到随包参考列均值，但该列生成来源仍需补充。上述不足不等于本次发现作弊。

## 下次交付前应完成

补齐 E235 原始源码快照、checkpoint 和 metadata 的包内相对定位；每项对照原始哈希。随后在没有旧研究目录的隔离条件下完成 warm refit，再把实际新模型预测纳入最终组装。将“冷推理”“181 专家重训”“E235 warm refit”“全祖先从随机初始化重训”分别命名和验证，不能互相替代。

原提交材料本次未改动。日志、全部新预测、模型、环境和审计脚本都保留在当前审计目录。
'''
(A/'复赛从零复现报告.md').write_text(text,encoding='utf-8')
print(A/'复赛从零复现报告.md')
