# 钢铁2历史机制与来源审查

**主要结论：目前没有证据证明强父模型已经达到不可突破的极限；有证据证明研究中同时存在起点丢失、父模型分布不匹配、小信号不稳定、训练与泛化分离，以及从反馈到下一轮工作的系统延迟。E235 / W07 的完整训练链已经找到，不能继续将“父源缺失”作为无法整合的理由。**

本次只读 D:\AI+钢铁2，写入本报告目录。没有运行或导入其训练代码，没有加载模型，没有重新训练/推理，也没有触碰任何进程或监督。读取了41个 causal_reset 完成复核，2059个源码/哈希/角色/索引覆盖检查全部通过。这些是审查检查数，不是2059次独立实验，更不是新的得分证据。精确逐项索引在 READONLY_EVIDENCE.json；完整机器可读报告为 REPORT.json。

## 1. 先纠正最关键的整合缺口

E235 完整训练源在 `research/20261002_until22/snapshots/19c608ff0c59b37bfb9b/`，其 warm_sharpness.py SHA256 为 `9a04c1994d89260079e1fd770929c782894a870aff590a44c338211cb6b793ce`。warm_sharpness.py、sharpness.py、experiment_worker.py 的冻结联合标识为 `19c608ff0c59b37bfb9b52ec1b489c88b17060cd368c20f1235fb8bdcc6df54d`。3个实际job、完整曲线、模型、原input及protocol均在该阶段目录；完整导出入口是 export_requested_e235.py / run_requested_e235.py / deployment_scope.py。

父模型不是只有一张提交CSV。`research/20261001_until20/baseline_protocol.py` 包含 cold canonical父、13pool expert、raw_w07_predict、calibrated_w07_predict、nested_bundle 和 get_parent_bundle。`parent_engine/w07/W07_RECIPE.json` 保存19个唯一member图及每个pool recipe/seed；同目录source/distribution.py可构造专家。`parent_engine/canonical/` 下有 canonical_parent.py、legacy_parent_protocol.py 和完整canonical_source/runtime及12个manifest源文件。`20261002_structural_reset/prepare_inputs.py` 和 `20261002_until22/prepare_session.py` 将这些同FIT模型的hash绑定到warm实验。

审查核对3个developmentfold ×8个parentstage，stage内部3fold calibration；13专家的 FIT 范围与对应阶段一致，canonical metadata声明的FIT/query数量一致，3fold FIT分区覆盖且角色排除成立；另核对3fold ×selection/refit ×13=78个warm expert源/权重/metadata。**这说明有重建所需链，不等于本次已冷重训验证或已可直接迁移GPU。**

旧 E235 worker 会把全2754行标签加载进进程，源码显示优化器使用FIT切片且outer在selection之后评估；本次未发现query梯度使用，但这不满足当前严格“query truth物理缺席worker”要求。迁移时必须提取只含FIT标签的capsule，把inner/outer打分留在独立scorer。不要原样上传旧worker。

## 2. 强父究竟由什么组成

W07 raw Time = `.35*actual_baseline + .15*mean(base7) + .5*mean(top16)`。代码变量base6实际上含7项；19个唯一member包括6个T2原expert和13个pool。校准量是自身FIT 3fold OOF上的 `mean(raw_W07 - T2)`，输出减去该均值。它是相对父版本的均值校准，不是用query标签拟合的MAE截距。

Canonical链包含有实际作用的低阶几何：pressure upper−lower、upper/lower除以abs(total)+1e−6、fuel/quality、coke/quality、coal/coke、fuel/coke、air/oxygen、hotair−throat；IMQ13个FIT quantile center，`1/sqrt(1+.5*(z-c)^2)`，fuel_rate×all_quality tensor和ridge .3联合log目标；Time PSpline17knots，主项二阶roughness10、交互项1，包含coal×quality、lowerpress×coke、upperpress×coke。cross-target模型学习logIron−.35logTime或−.5logTime，再用预测Time重建Iron。

原完整输出不能简化为一个MDV2网络：MDV2Time=.75V20Y+.25residual；`original_product=round10(.5MDV2Time+.25upstream_first+.25member1)`；`actual_baseline=2original_product-.5(member0+member1)`；T2Time=.5actual_baseline+.5mean6，Iron=V20YIron。替换actual_baseline、漏round10或混淆upstream_first/restoredexpert，都会比较另一个模型。

13pool专家只直接使用10字段：total_press_diff、upper_press_diff、lower_press_diff、furnace_throat_temp、hot_air_temp、coal_rate、all_quality、air_press_ratio、spout_no、coke_rate。自身FIT标准化后，独立field GELU与product+linear-pair坐标，经field-specific矩阵层、additivehead，`exp(clamp(logmedian_yFIT+head,-25,25))`解码。原median loss为physicalMAE/FITmean，auxiliary_quantiles recipe另加.2归一化pinball(.1,.9)。各recipe/seed是历史固定来源，不能忽略其原配置。

## 3. E235并非整条更新只有5%

`Time_new=W07_Time+Σ c_j(vθ_j−v0_j)+FITmeanTime*Coupling(vθ/FITmeanTime)`，Iron原样保持。12个普通pool系数.03125，pool_base_260975系数.05267857142857143，总和.4276785714285714。13→32 GELU→1的coupling最后层零初始化，但其输出**不再乘这些pool系数**。因此单expert变化确有稀释，不能说E235的全部更新只有5%或必然被42.77%上限限制。

E235同时训练13个共享body/median头，auxiliaryquantile尾头冻结，保留原FIT归一化和targetlogcenter。完整pooled输出physicalTime MAE/FITmean，SAMradius.05，AdamW lr.0003、wd0，batch128，clip5。SAM恢复参数后用第二次梯度，原CPU RNG被恢复；GPU移植要增加CUDA RNG及真实optimizer状态合同。

## 4. 实测结果与可靠性

| 机制 | 三折相对同fold同recipe W07分数变化 | 结论 |
|---|---|---|
| E235 SAM pooled | +.0018031362 / +.0003640411 / +.0044604928，平均+.0022092234 | 初测小幅正，不能代替稳定性 |
| E254 相同机制变更训练随机序列 | −.0113625022 / +.0020719467 / −.0167696765 | 两折退步，初测收益不稳 |
| E217 ordinary pooled | +.0016452264 / 0 / +.0039394347，平均+.0018615537 | 小信号，第二折继承0 |
| E215 member监督 | +.0026455990 / −.0024020760 / +.0027041800 | 混合，不是全折优胜 |

E235原selection epochs=1/16/11，fullFIT采用预先固定median11，2754行全量head重训。官方用户回执E23596.5136、E21796.5084、同11轮去SAM的IC01为96.4992；平台未在本次独立查询。IC01的本地FINAL_REVIEW仍为official=null，报告不将这个过时字段当成没有结果。IC01是有价值的同clock对照，但梯度计算量由两遍变一遍；这一次官方差异支持保留SAM强对照，不证明所有结构都应使用SAM。E235完整包SHA256 `010e0e6acd4cf612dd646fa9c77d6196f9af3f22444b02a343c8891a15cd4d7a`。

初测、重排、官方结果共同说明：没有可据此宣称96.52的候选；tiny improvement不稳定。seed改变也会改变coupling初始化，因此不唯一归因为训练顺序。该证据排除的是该已测配方的稳定突破主张，并不排除SAM或13expert全部家族。

## 5. 为什么一直难以转成突破

**父世界变化有实测支撑。** dev0 selectionFIT1100使用733/734 OOF teacher，inner276使用1100 teacher；outerFIT1376使用917/918 teacher，outerquery689使用1376 teacher。事后同row切换parent后A/B平均绝对变化分别1.1493/.9112分钟、残差符号改变82/1100与16/276。A/B signed残差gap .52795，spout组成仅解释.04876，within部分.47919；共同TR-OOF后gap仍.50848。不能用一个全局偏移解决，也不能仅归因样本量；成员、预处理及校准同时变。事后B的TR-OOF涉及其他B标签，不能拿回当selection teacher。

**冷替换经常先丢失强父已有的结构。** cold cross-target exchange虽略胜privatecontrol，innerTime约7.013分钟仍远逊W07约4.990；cubic learnededge从8.174改善到6.024，FIT4.278，仍有泛化gap；privilegedteacher约9.66分钟本身弱，无法成为强蒸馏目标。Hodge cycle从25.87分钟压到1e−6，inner仅6.23687→6.23201，仍远逊父。数学性质被优化不等于最终风险降低。

**warm和memory另有监督/梯度问题。** 很多真实active机制FIT改善、inner恶化或选0；crossmoment gate真实变化但active−masked差异约0.0000584分钟，实际路径几乎没有影响；Fishr方差风险下降但最好点0。这与冷替换欠拟合是不同问题，不能统一解释为“CPU/GPU不够”或“该类网络已经失败”。

**吞吐损失不只在训练。** 近期8pair审计中7pair有FIT计时，合计211.43秒、median5.21秒、5/7低于7秒，但source-ready→launch例子约248–283秒、lastcold→rootreview约120–684秒，每pair8次freshprocess冷导入各约20–34秒。计时仅局部样本，不是全天平均；足以说明单纯堆GPU线程无法解决准备/串行闭环/复核排队延迟。应使用已验证的常驻执行器处理冻结job，改变代码时只跑必要gate，完整finalizer仍保留独立进程；研究决定和候选交付应有分离的队列与提前冻结时限。

## 6. 最值得保留的组件与不能夸大的证据

1. **完整W07/T2低阶几何、真实同FIT 13expert初始化、原output解码链**：必须保留作强对照，也可为新结构提供合法FIT teacher/初始化。不要降格成仅testCSV。
2. **E235 pooled physicalL1和SAM强对照**：已提交、可重建，值得作为比较起点；不是“已证明最优”或新收益保证。
3. **label-aware memory + training-only physicalTime companion**：共享aux梯度对相同detachedcontrol有实效；dev0shared4.94607胜parent4.98994，但dev1冻结26shared4.72140仍逊parent4.71132。因此是可继续研究的表示组件，不是合格新包。
4. **真实反馈驱动的机制提案/执行基础设施**：当前source、freeze、review和历史replay存在，不能说毫无自主闭环；仍不可把有限prefix replay称完整Dream-RSI、盲OODpolicy评估或预测NN自己写科研代码。

Physicalcompanion图SHA256 `7bf7ae2f2ef5db12611cf0f8a4f83891923f3c6c55fe06be18696db873de904a`，adapter SHA256 `28deed47d36d0022e874a624e7ee317f2fa852705ee02ee06895bd0c81e58b68`。归一化label=(Time−FITmedian)/FITstd，main输出parent+FITstd*primary，aux输出FITmedian+FITstd*aux；两项都physicalL1/FITmean，权重1+1，aux不部署。detached/shared只改变aux到共享latent的梯度。selfmemory对角排除，但FITlabel globalmean/std并不逐行独立。MetaBalance曾试过，dev1比原shared更差，不能再将“平衡aux梯度”换名当未探索。

## 7. 下一轮应怎么组合

优先把已经找到的完整强父链移到合法FITcapsule和GPU中，先通过同函数输出及真实状态恢复，再开始新机制。现在缺的是**强起点可比较、训练/服务任务一致、最终物理目标直接监督、跨fold复核**同时成立的结构，不是缺一个新名词。

提出给独立研究模型的最小测试，而非立即启动或承诺收益：

- 检查同一个合法teacher在correction训练和serving保持一致，配对现有OOF→fullFIT世界切换及parent-only。必须先查旧V36/disjointteacher和Steel2原历史，重名重复的部分不重开。
- 在完整强父低阶几何和最终physicalTime监督上，检验全21连续输入加类别的共享表示是否提供实质互补；配对detached/sharedphysicalcompanion，而不是同时加入十个模块。此前fieldbridge等负结果必须列入同构审查。保持SAM强对照，避免把仅10字段13expertwarm等同全输入新结构。
- DeepSeek和本线结合前，先在合法同FIT同fold同单位的训练OOF residual上测互补，选少数不同机制families做crossfit combiner。141个cache逐位复现不代表141个独立信号，本审查不验收DeepSeek；历史test预测不能成为监督，不能按官方反馈调组合权重。

所有新机制仍只own-inner选择完成checkpoint后冻结，outer仅最终blind检验；未看分支不造收益。noise floor未校准，parent不是已证极限，fullrawcontext/teacher一致性的组合也尚未证明能赢。GPU可以缩短计算，但应先修正证据链与任务定义，再让独立提案模型以真实反馈调度。

## 8. 路径与重建入口

以下路径均为只读源；完整SHA256在REPORT.json source_index中，全部已按文件实际内容复核。

- `D:\AI+钢铁2\research\20261002_until22\export_requested_e235.py` — SHA256 `9a795f59fc7156a0e72ca6986f1df43acac001a0bfa4b8a72736bbbb701e301d`
- `D:\AI+钢铁2\research\20261002_until22\run_requested_e235.py` — SHA256 `b74e50cfe5556908c4e4ef18df0b6e04916022a6856acfa76d2b7de09fdaec28`
- `D:\AI+钢铁2\research\20261002_until22\deployment_scope.py` — SHA256 `33f4728fed9dd64b5b8ba2fff8e0dfa69735af033b7b6e9b80778b0661d00473`
- `D:\AI+钢铁2\research\20261001_until20\baseline_protocol.py` — SHA256 `2247afc6792f18ef45f4731ff6476cc98881970a553f550d3eeeaba66398d164`
- `D:\AI+钢铁2\research\20261001_until20\parent_engine\w07\W07_RECIPE.json` — SHA256 `e47189aa559c90478740081f151ca8f60efc4a61e2169fd652c60642c862bd09`
- `D:\AI+钢铁2\research\20261001_until20\parent_engine\w07\source\distribution.py` — SHA256 `24742f66dd3e40fe85d28218e8062f55a86b74c9501bc0602247bec6cdbf6f49`
- `D:\AI+钢铁2\research\20261001_until20\parent_engine\canonical\canonical_parent.py` — SHA256 `26d463f39976c798d0731b5e4e21ef282fa5e8ab6944e5ef2fbae31d905f10ff`
- `D:\AI+钢铁2\research\20261001_until20\parent_engine\canonical\legacy_parent_protocol.py` — SHA256 `3049d0755b45e676383fbc3e0d1fdd8840b2b19b548a0b8ae4fe4a58ab9da431`
- `D:\AI+钢铁2\research\20261002_structural_reset\prepare_inputs.py` — SHA256 `1b68a5e4395aa612b9438ddb4b4c8215e4d7804aec94ac0859369b2374a1126a`
- `D:\AI+钢铁2\research\20261002_until22\jobs\E235_WarmExpertSharpness__dev0.json` — SHA256 `2f3df540d293de55b48127798a572bc9d0a6d6fc48a992096fa3845b26448d65`
- `D:\AI+钢铁2\research\20261002_until22\jobs\E235_WarmExpertSharpness__dev1.json` — SHA256 `aae89d6c119624173cdf8d646013fceac971f1c3ebac6f7dcfdd3cae34de0bf5`
- `D:\AI+钢铁2\research\20261002_until22\jobs\E235_WarmExpertSharpness__dev2.json` — SHA256 `badca6b945002f89afaaf04836b4717c783d7420a0effbcc1f08e232ff0793cc`
- `D:\AI+钢铁2\research\20261002_until22\data\dataset.npz` — SHA256 `bb67ba7d846f9f0cd8fb3930b02cdab968a2c7f022ff322d5d8fb2a1d9d28841`
- `D:\AI+钢铁2\research\20261002_until22\data\protocol.json` — SHA256 `f95e0375746ebe7ab5c9f0f6e8837eafcadb4bad50f272b4ee31bba1a7227abd`
- `D:\AI+钢铁2\baseline_96p513\复赛_train.zip` — SHA256 `ff2638023a5aeaba75c98caf6f462c9793f79b2824fece478bc502a295ce585e`
- `D:\AI+钢铁2\research\20261002_until22\snapshots\19c608ff0c59b37bfb9b\warm_sharpness.py` — SHA256 `9a04c1994d89260079e1fd770929c782894a870aff590a44c338211cb6b793ce`
- `D:\AI+钢铁2\research\20261002_until22\snapshots\19c608ff0c59b37bfb9b\sharpness.py` — SHA256 `0d434594faa7ed8a51d8a96028816778838481a6b8ddda468fa0ae272fee84b9`
- `D:\AI+钢铁2\research\20261002_until22\snapshots\19c608ff0c59b37bfb9b\experiment_worker.py` — SHA256 `b773bdf1865c804a16646363d9ff68d73f562a7ef3502d632394cdc449561cf1`
- `D:\AI+钢铁2\research\20261002_until22\USER_REQUESTED_E235_DELIVERY.json` — SHA256 `482da1bdb2c1441576d8a4945745c498422b16937187d68f0e34fec3460b6990`
- `D:\AI+钢铁2\research\20261002_until22\OFFICIAL_RECEIPTS_20261003.json` — SHA256 `57745fd050d7aeedaf42fbe13dd1546c1ccaacf5dfe9f674a5d1620ddbf5eadf`
- `D:\AI+钢铁2\research\20261003_causal_reset\releases\information_candidate\FINAL_REVIEW.json` — SHA256 `97d8954dc9ba5906ed76f8fe0af8cb2b12a16cfe5ffff68bda7697b449e5a4b6`
- `D:\AI+钢铁2\research\20261003_causal_reset\reviews\PARENT_WORLD_DIAGNOSTIC_ROOT_RESULT_REVIEW.json` — SHA256 `8057eb542165bcf39c8e3c7b50dc7782a46f79b761a3cf2de85df5068b0791a1`
- `D:\AI+钢铁2\research\20261003_causal_reset\reviews\PHYSICAL_COMPANION_ROOT_ENGINEERING_RESULT_REVIEW.json` — SHA256 `cd5c18cf3c9dca76e3aa777738f5348919f2aeb660f082f88f48223faa17e6eb`
- `D:\AI+钢铁2\research\20261003_causal_reset\reviews\PHYSICAL_COMPANION_FIXED26_ROOT_ENGINEERING_RESULT_REVIEW.json` — SHA256 `47a4d16115ccb0ec69cf77ab2f4155eba466df5d8b9ccf5e0310244fde3d89c1`
- `D:\AI+钢铁2\research\20261003_causal_reset\reviews\THROUGHPUT_CAUSAL_AUDIT_20261004.json` — SHA256 `d572c355fd71e3a55863601a1cdd5856a678a26c97f5834b3b9e098d3ec6a8bf`
- `D:\AI+钢铁2\research\20261003_causal_reset\model_dream\frozen_physical_companion_76c9c22153a6\source.py` — SHA256 `7bf7ae2f2ef5db12611cf0f8a4f83891923f3c6c55fe06be18696db873de904a`
- `D:\AI+钢铁2\research\20261003_causal_reset\model_dream\frozen_physical_companion_76c9c22153a6\adapter\main.py` — SHA256 `28deed47d36d0022e874a624e7ee317f2fa852705ee02ee06895bd0c81e58b68`

附：41个当前已读rootreview的完整路径与哈希见REPORT.json causal_reset_review_index；逐项索引和角色核对见READONLY_EVIDENCE.json。当前无新训练、无新候选、无新官方成绩。
