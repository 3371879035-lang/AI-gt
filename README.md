# AI-gt — 当前接手入口

> **当前复赛已评分最佳：ProductAugmented＝96.5067**
> Iron WMAPE `0.035057`；Time WMAPE `0.034810`；`synthetic_round2_v2`，322行。

分数来自用户提供的官方评测回执，助手未独立查询排行榜。冠军唯一机器指针为 [CURRENT_BEST.json](CURRENT_BEST.json)，不以本地CV成绩替换。

2026-09-27 [研究模型驱动的两代结构探索](work/agent_dream_20260927/REPORT.md)：完成跨样本记忆Attention、掩码预训练及读反馈后生成的结构子代，共15个任务（11个机制/对照臂、4次基准复跑），动态并行最高5进程。单折初筛未超过本地Product参考，不生成新提交包。策略选择已接到实际训练队列；保留真实父子反馈与负结果，不把零修正退回父模型称为结构提升。R09训练规模与4折敏感性合同已冻结、尚未执行。

2026-09-27 最后一次提交回执：**AugmentedSparseJoint＝96.5002，低于当前最佳 0.0065，未晋级**。[回执](work/structural_dream_20260927_r04_submission/official_feedback/OFFICIAL_SCORE.json) · [历史对照与选择失误复盘](work/submission_review_20260927/REPORT.md) · [后续提交选择规则](SUBMISSION_SELECTION.md)。其本地历史确认96.519128未转化为官方提升；开发差 -0.001808、旧确认差 +0.019241 原本冲突，旧确认不能独自裁决最后一个名额。原ZIP保留作证据，不再标记为待评分优先候选。

2026-09-27 后续反馈闭环：[两代机制、固定组合与新种子验证报告](work/feedback_dream_20260927/REPORT.md)。70 个训练/评估任务全部结束。R09新机制在同四种子的历史确认本地对照上从 96.498443 提升至 96.503394，尚无官方回执，不能声称提交它就会更好。当时因旧确认较高而优先R04的决定已在上述复盘中纠正。

2026-09-27 再次转向结构研究：[联合平滑函数与乘法表达](work/smooth_dream_20260927/REPORT.md)。两阶段八个配置已完成；本地最好 96.244021，低于同数据、同划分和部署方式的原配方 96.292033。未评分确认集、未导出新提交包。保留数值失败与修复、真实父子反馈、负结果和策略回放，不继续小幅扫描这组配置。

2026-09-27 补齐[多轮本地历史对照](work/local_history_20260927/README.md)：复核 240 个逐行预测文件。近期 R04–R11 同种子组的历史最高为 R09 的 **96.293289**，所以最新 96.244021 对历史最高的差为 **-0.049268**；原 96.292033 是本地参考而非历史最高。R09 四种子为 96.295195，同四种子对照为 96.293143，另组列示。后续须同时展示父版本和同条件本地历史强版本；官方分不进入本地差值。

## 直接使用当前冠军

2026-09-27 午后研究历史：[第五轮三线对照](work/structural_dream_20260927_r05/README.md)、[第六轮精确保留主干](work/structural_dream_20260927_r06_exact/README.md)。共 84 个训练/评估任务，检验 5 项新机制。当时保留R04候选；其最新官方结果与选择纠正见本页顶部。全套失败记录、曲线和隔离复核一并保存。

- [精确提交ZIP](work/structural_dream_20260927_r03_submission/submission/求放过_ProductAugmented_322_submission.zip)；[预测CSV](work/structural_dream_20260927_r03_submission/submission/result.csv)；[官方回执](work/structural_dream_20260927_r03_submission/official_feedback/OFFICIAL_SCORE.json)。
- [交付与线上复盘](work/structural_dream_20260927_r03_submission/README.md)：相比上一冠军 96.5011 提升 0.0056；本地确认排序与本次线上排序相反。
- 铁量不变；时长为半权重 MDV2 加半权重双种子 ProductAugmented 专家。新增神经网络尚未保存权重或完成独立冷复跑；下列CI及模型二进制说明仅属于V20Y基线。

## 历史 V20Y 基线与复现


- [独立代码＋实际训练模型ZIP](work/v20y_final_20260926/V20Y_96_4786_Code_Model.zip)
- [完整训练／加载／验证说明](work/v20y_final_20260926/README.md)
- [精确已提交ZIP](work/v20y_final_20260926/submission/submission.zip)
- [精确预测CSV](work/v20y_final_20260926/submission/result.csv)
- [官方回执及V20X失败对照](work/v20y_final_20260926/OFFICIAL_SCORE.json)
- [GitHub独立冷训练成功记录](https://github.com/3371879035-lang/AI-gt/actions/runs/36237770251)
- [云端数值复现核验](work/v20y_final_20260926/audit/CI_NUMERIC_VERIFICATION.json)

**不是只有模型指纹：本目录实际保存了模型二进制、完整源码、必要数据、精确提交和独立代码模型ZIP。** ZIP解压后安装冻结依赖，可直接加载模型或重新训练，不依赖其他会话附件。

```bash
cd work/v20y_final_20260926
python -m pip install -r requirements.txt
python run.py predict --model-dir models --out-dir reproduced
python run.py verify --generated reproduced/result.csv
```

从头训练：`python run.py train --data-dir data --model-dir models_retrained`；随后把predict的model-dir改为models_retrained。必须用新目录，防止覆盖冻结模型。运行前请看完整README。

## 版本与复现

公式：`I_Y=I_V18E+2.5*(I_V19A-I_V18E)`；`T_Y=T_V18E`。这是既有函数的外推＋目标级保留，不是新神经结构或历史蒸馏模型。

- 精确提交ZIP SHA256：`e20b9aa7fde0e1719cd7bdb27cf29492a362c1f4f413e52c7133831f5b5c3ee7`
- 精确CSV SHA256：`d6264a891299a8f846cd6e58e026b5ad44fa735f28d27b24391dcaafc25d8852`
- 仓库代码模型ZIP SHA256：`e523f1394f42ed9806cd97301d549f081487bd76f35d9d16f07d54e683a9c98c`
- 云端冷训练最大绝对预测差 `3.0002e-10`，15项测试通过。

重训数值与参考在绝对容差1e-8内一致，但十位小数边界导致CSV文本SHA可能不同；不可说冷训练逐字节一致。原始提交另行按字节保存。训练不读取参考CSV，推断按特征计算、不按样本ID查表。

## 其他状态

- V20X双目标2.5倍：96.4731，Iron .035057，Time .035482；未晋级。
- V19A Iron＋V18E Time：96.4769，历史冠军，原目录保留。
- V19A原始双目标：96.4751；V18E：96.4745。
- V19B原始候选仍未直接评分。V20X测试的是它的Time增量放大版，不能给原V19B编造官方分数。
- 叶树探针：96.4759，未晋级；V18F：撤回未提交。
- [完整版本账本](SUBMISSION_LEDGER.csv)、[总状态](COMPETITION_STATE.md)、[历史研究索引](releases/DREAMRSI_INDEX.md)。
- [CPU非树研究](work/non_tree_cpu_20260926/REPORT.md)八套最终流程未通过事前大幅增益门槛。研究过程与已评分冠军分开。

V2官方输入为四个样本／特征CSV；样本匿名编号不代表时间，当前任务不需要旧小时／变料表连接，见 [官方V2说明](work/round2_v2_20260922_96.2534/data/README_official.txt)。不要再据旧网页混用数据版本。

本次交付解决代码模型复现。正式赛事材料仍需核对技术报告、参赛信息、上传命名等；不代替组委会的最终认可。私有仓库保持私有，赛事数据不对外公开。

更新：2026-09-26。后续实验不得覆盖冻结版本。

## 下一代研究闭环（2026-09-26）

[MassDream/RRSI v2.1 运行报告](work/massdream_rrsi_v2_20260926/REPORT.md)已经归档：真实研究代理反馈提案、三轮共12,288个程序变体、18个配方/54个候选折、18个轮转对照候选折和2个冻结后的确认评估。第二轮发现搜索过度集中到同一模型族，第三轮修正并实际运行。

提交前本地验证未超过V20Y；2026-09-27用户回执确认TimeResidual以96.4825刷新最好成绩。加深Attention的训练分提高但验证分下降，单折泛化诊断与完整失败结果均保留，不把程序数量或工程完成当作官方涨分。

- [完整实现与复跑说明](work/massdream_rrsi_v2_20260926/README.md)
- [模型提案与反馈日志](work/massdream_rrsi_v2_20260926/AGENT_RESEARCH_LOG.md)
- [机器状态与结果](work/massdream_rrsi_v2_20260926/STATUS.json)
- [完整研究包](work/massdream_rrsi_v2_20260926/delivery/AI_gt_MassDream_v2_1_CPU_20260926.zip)（研究工程及证据，不能作为比赛结果ZIP上传）
