from pathlib import Path
import json, hashlib, shutil
R=Path(__file__).resolve().parent
m=json.loads((R/'validation_metrics.json').read_text())
t=json.loads((R/'outputs/training_manifest.json').read_text())
a=m['mean_scores']['3'];b=m['mean_scores']['5']
rows='\n'.join(f"| {p['folds']} | {p['seed']} | {p['baseline']['score']:.9f} | {p['candidate']['score']:.9f} | {p['gain']:+.9f} |" for p in m['partitions'])
text=f'''# Round 16：交互响应、目标分离与联合修正

## 结论

原有种子20261031、42、20261101保持不变。最终口径将内层校准OOF也统一为生产使用的seed20261031，并全部从头重训；完整OOF分数分别汇总后取均值：

| 指标 | Round15同口径重训 | Round16同口径重训 | 增益 |
|---|---:|---:|---:|
| 三折三种子均分 | {a['round15']:.10f} | **{a['round16']:.10f}** | {a['gain']:+.10f} |
| 五折三种子均分 | {b['round15']:.10f} | **{b['round16']:.10f}** | {b['gain']:+.10f} |

五折均分超过96.45；三折仍差{a['gap_to_96_45']:.10f}，**二者同时达到96.45的目标尚未完成，96.5也未达到**。用户已回传的平台Round13分数96.5308沿用为历史记录。本轮没有平台提交，没有新平台成绩。

最终配置在UTC 2026-10-31 15:27:27冻结，随后在新种子914731重新训练。三折96.4396408275、五折96.4521818499；相对同时新训的Round15分别提高0.0018724972、0.0075377731。没有看见新种子分数后修改配置。该种子仍使用原2754个标签，并不是新增独立测试集。

## 验证明细

| 折数 | 种子 | Round15 | Round16 | 提升 |
|---:|---:|---:|---:|---:|
{rows}

完整分区提高数为{sum(p['gain']>0 for p in m['partitions'])}/8。单折不全提高：原24折中{m['positive_old_outer_folds']}折提高；新8折中{m['positive_new_outer_folds']}折提高。加入新种子的四种子均分为三折{a['four_seed_mean']:.10f}、五折{b['four_seed_mean']:.10f}，但主验收口径仍为原先约定的三种子。

## 1. 先修正一个历史校准复现差异

冷启动重训旧外层折时发现：历史Round9缓存的内层OOF使用94127，run_round15.inner_oof及全量生产、新确认种子使用20261031。索引和标签一致并不能保证内部划分一致。初筛缓存回放可以完全复现旧预测，但不能据此说生产一致的冷启动预测也完全相同。

因此本轮没有继续沿用缓存作为最终验收：冻结的模型和所有新步长不变，最终24个开发外层折全部重新训练其3个内层模型，统一为20261031。新确认种子及两次全量训练本来已使用该口径，无须改模型或预测文件。历史缓存口径与统一口径均保留，后者为最终主结果。这是复现流程修复，不是根据分数挑选内层种子。

上一轮已公布历史三折96.4279718506、五折96.4441545711；本轮历史缓存回放的候选为96.4361188542、96.4539565217。它们与本报告首表的完全重训口径必须分开，不能把校准种子变化计作新增模型算法的贡献。证据见calibration_protocol_audit.json和historical_calibration_replay/。

## 2. 研究假设与实际转向

本轮开始检验“有限样本参数不稳定是否是主要瓶颈”：以完整Round15为起点，测试主曲线雅可比校正、精确非线性输入方向重拟合、预测投影蒸馏、参数不确定性积分，以及严格限制在外层训练集内的子样本集成。

完整主结构重拟合并没有形成足够稳定的新收益。最终胜出的并不是把所有主结构成功重写，而是补上此前遗漏的喷煤量×品位交互响应的局部敏感度，结合响应坐标交互和核范数惩罚，并对两个输出分别选择固定全局步长。时间端将有重叠的两个基底联合求系数，避免把两个独立修正直接相加。

全量Round15训练分数低于其OOF分数是一个实测诊断现象，不是证明数据有问题或证明某层必然错误。旧模型含多层交叉拟合校正及带符号步长，训练分数并不由当前最后一层直接最优化。本轮把这个现象作为检验修正重叠、过度补偿的线索，未据此改写评价口径。

## 3. 实验范围

| 家族 | 初筛配置数 | 内容 | 最终处理 |
|---|---:|---|---|
| 主曲线切空间校正 | 96 | 系数/形状雅可比、mean/sign/Huber、不同正则 | 未保留 |
| 双变量交互响应导数 | 96 | coal_rate×all_quality的局部导数、门控及曲面 | 保留部分 |
| 精确非线性方向重拟合 | 22 | 不只一阶展开，实际改变曲线输入并重拟合 | 未保留 |
| 教师预测投影 | 24 | 训练折模型预测投影到紧凑曲线/导数空间 | 未保留 |
| 跨响应坐标交互 | 48 | 主曲线导数与其他已拟合响应相乘 | 保留部分 |
| 参数不确定性积分 | 16 | 局部协方差、128个成对Sobol扰动 | 未保留 |
| 核范数交互 | 32 | 对称二次交互矩阵的谱收缩 | 保留部分 |
| 训练折内子样本集成 | 1套方案 | 每外折3个90%子样本，重建内部OOF | 未保留 |
| 时间侧联合响应校正 | 4 | 两种基底拼接，分块岭惩罚联合拟合 | 保留1个 |

七个主要初筛家族共334个配置，在种子20261031的三折及五折比较。另有多步长预测版本、11个候选在六套分区上的复验，以及4个时间联合配置的复验。配置数、预测版本数均不等于独立完整模型训练次数。所有候选及失败结果保存在results/和logs中。

训练折内集成实际进行了9次完整Round15拟合及27次新的内层R8拟合；其单种子三折最优混合96.4240967830，仅比对应基线96.4240869754提高约0.00000981；纯集成96.4215219029。这个具体集成方式无实质收益，不能据此宣称一切方差控制无效。

尝试获取TabICL回归依赖，但包索引未找到可用分发，外部访问受DNS失败阻碍。**没有运行TabICL模型，也没有它的准确率或比赛成绩。**

## 4. 冻结模型

设p15为原Round15预测，以下修正均在当前外层训练标签上拟合。最终使用固定、对所有样本统一的步长：

    log(p16_iron / p15_iron)
        = -0.5 * iron_surface
          -1.5 * iron_response_transport
          -0.75 * iron_nuclear_norm_interaction

    log(p16_time / p15_time)
        = -0.25 * joint_time_response

iron_surface使用二元交互曲面及其导数的基底，拟合铁量相对时长0.38次幂的创新方向；iron_response_transport使用时间响应导数与其他已拟合响应构成的坐标，保留其铁量输出列；核范数分支以12个核心输入的二次形式表达共享交互。核范数优化用至多120步谱阈值迭代，不附带全局最优性证书。

时间联合分支将门控交互导数与响应坐标交互放入同一个岭回归系统，两块正则系数均为100。它不是把两个各自拟合的修正机械叠加。此实现仍然是结构化校正，不应被描述为已恢复真实生成公式。

出现负步长意味着开发验证更支持反向的固定修正，而不是沿训练残差拟合方向继续增强；这与既有多层修正的重叠/偏差相容，但不能单凭负号确认原因，更不能解释为已证明的工艺因果关系。

## 5. 选型与验证边界

334个初筛配置及后续联合/分目标步长选择使用的是反复复用的开发划分。因此，新结构的拟合只看训练折标签，并不等于整个研发过程已经完成完全嵌套、独立的统计验证。分目标选择和负步长选择本身也消耗了开发集信息。

冻结后的914731只用于一次确认；这些仍是同一批标签。继承旧模型的无标签输入协议：部分生成曲线坐标使用公共训练和测试特征（包括当前外层验证特征）；所有监督拟合仍只用当前训练标签。样本ID仅关联和输出。这属于明确记录的传导式无标签上下文，不把它称作严格归纳式验证。

固定预测下，对样本行进行2000次配对重采样，并将同一行跨种子的误差差配对平均，增益95%区间：
- 三折：{m['conditional_uncertainty']['3']['paired_row_bootstrap_95pct_gain_interval']}
- 五折：{m['conditional_uncertainty']['5']['paired_row_bootstrap_95pct_gain_interval']}

这些区间不包括重新训练、反复选型和开发集适应性带来的不确定性，不能作为隐藏测试上必然提升的证书。尤其新种子的三折增益明显小于开发均值，不能把开发集增益直接外推到平台。

## 6. 与此前研究思想的关系

本轮工程做法是：共享已有训练折模型、响应基底和矩阵统计；限制候选表示；按真实执行历史排除无收益分支；联合拟合重叠基底；保留冻结配置与未用于本轮选型的新划分确认。这是对“共享子计算、结构化搜索、研究历史复用、搜索约束”的工程适配。没有重新实现OpenAI ETH或Anthropic3-SAT算法，也没有证明复杂度改善；没有训练完整Dream-RSI策略或复现RRSI实验。不能把普通回归加速说成复杂性理论定理的直接应用。

## 7. 执行与复现证据

初筛阶段重训24个原有外层Round15流水线，复用历史内层OOF并核对训练索引/标签，完全复现了历史预测。发现内层种子差异后，最终验证的32个外层流水线及96个内层R8全部从头拟合；新模块在每个折上重新训练。包含失败/诊断路线及两次全量训练，本轮累计68次完整Round15基线流水线拟合、132次新的内层R8拟合（非参数/步长变体数）。完整外层记录见validation/，旧口径另行归档。

全量模型重新生成内部三折OOF，训练新候选并导出548条预测。重建Round15的测试CSV与原上传Round15逐字节一致；Round16保存模型后的重载推理与首次输出也逐字节一致。独立目录再训练结果见reproduction_manifest.json，不能用重载代替从头重训。

预测相对Round15的平均绝对变化：铁量{t['mean_abs_change_vs_round15'][0]:.6f}、时长{t['mean_abs_change_vs_round15'][1]:.6f}；最大变化{t['max_abs_change_vs_round15'][0]:.6f}、{t['max_abs_change_vs_round15'][1]:.6f}。按字段原单位计。所有548条ID完整唯一且顺序对齐，数值有限且为正。提交ZIP根目录只有result.csv。

CSV SHA256：`{t['prediction_sha256']}`。
配置SHA256：`{m['frozen_config_sha256']}`。

## 8. 复现命令

    python -m pip install -r requirements.txt
    python run_round16.py predict
    python run_round16.py train
    python run_round16.py validate --rebuild --seeds 20261031 42 20261101
    python run_round16.py validate --rebuild --seeds 914731

predict从已保存模型推理；train从头拟合全量模型及内部三折。validate不加--rebuild会复用已经保存的本轮逐折结果，仅汇总；加--rebuild会重训全部基线及内部三折。不要把读取验证记录说成新训练。重现历史筛选可先执行cache16.py生成当前外层模型缓存，再调用各screen_*.py；包中为节省空间不含785MB的临时完整折模型缓存，但保留源码、内层历史证据、OOF数组、最终模型和日志。

## 9. 本轮结论

最终五折三种子均分为{b['round16']:.10f}，冻结新种子五折为96.4521818499；三折均分为{a['round16']:.10f}。是否同时达96.45：{m['target_met_both_development_means']}。改进不是更换评价种子得到的。纯粹增加集成、平滑或参数积分没有形成有用收益；有结构的交互响应与分目标联合处理更有效。但目前证据不足以宣布不可约噪声下限、准确恢复生成机制，或保证线上96.6。
'''
(R/'research_report.md').write_text(text)
readme='''# Round16 synthetic_semifinal_v2 研究检查点

主结果与边界见 research_report.md、validation_metrics.json。目标是原有3种子的3折和5折均分都达到96.45；本轮仅5折达标。

## 环境与运行
```bash
python -m pip install -r requirements.txt
python run_round16.py predict
python run_round16.py train
python run_round16.py validate --rebuild --seeds 20261031 42 20261101
python run_round16.py validate --rebuild --seeds 914731
```

仅加载自己信任的joblib文件。训练依赖公开数据与本包源码，不需网络服务或外部账户。CPU线程设为1，验证默认3个并行进程；内存不足可以加--jobs 1。

predict为模型重载。train会覆盖outputs/中的模型和预测，并从头重训内部3折及全量流水线。validate若不传--rebuild，会读取validation/中的已保存结果；加--rebuild重训全部外层与内层模型。若只要重算已保存的指标，可以直接validate。

数据与旧源码在previous/dependencies/。previous/results中的Round15 OOF用于回放对照，不用于新折模型拟合。部分旧模型使用全部公开无标签输入估计坐标；监督部分仅使用各训练折标签。完整开发选型并非嵌套独立验证，新种子也不新增标签。

## 文件
- frozen16.json：在新种子确认前冻结的配置。
- model16.py、pair16.py、transport16.py、lowrank16.py、joint16.py：新模型。
- setup16.py、previous/：数据路径及历史依赖。
- outputs/model16.joblib、outputs/result.csv：已训练模型与提交数据。
- results/：所有初筛、重复验证、选择和逐样本预测数组。
- validation/：32个冻结模型的外层折结果与索引。
- validation_metrics.json：汇总、验证范围、条件重采样。
- reproduction_manifest.json：独立目录从头重训及CSV一致性。
- logs/：本轮真实运行记录。配置/步长版本不是完整流水线训练次数。

最终开发及确认验证的内层seed统一为20261031；此前94127的缓存回放另存historical_calibration_replay，不作最终验收。历史源码中保留了原研发路径回退，交付正常入口优先使用本包relative previous目录；独立目录复现已核对导入源位置。临时785MB外层模型cache未打包，执行cache16.py可以重新生成，复用前按索引/标签校验历史内层OOF。
'''
(R/'README.md').write_text(readme)
summary={'families':m['screening_families'],'joint_response_configurations':4,'seven_family_screening_configurations':sum(v['screening_configurations'] for v in m['screening_families'].values()),'repeated_shortlisted_candidates':11,'complete_round15_pipeline_fits_this_round':68,'breakdown':{'development_baseline_refits':24,'new_seed_baseline_refits':8,'within_fold_bagging_refits':9,'fresh_uniform_development_refits':24,'two_full_data_refits':2,'extra_old_fold_audit':1},'new_inner_r8_refits_this_round':132,'full_fit_executions_planned_and_recorded_separately':'See outputs/training_manifest.json and reproduction_manifest.json','configuration_counts_not_independent_fits':True,'no_platform_submissions':True,'blocked_unevaluated':['TabICL regression checkpoint/dependencies unavailable: no fit or accuracy result'],'selection_scope':m['validation_scope']}
(R/'experiment_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
print('Report and README generated')
