# 2026年10月1日22点交付检查

本次晚间延续在 D:\AI+钢铁 执行。22点是检查点，按用户最新授权，有依据的新有限研究线继续完成。未访问钢铁1或钢铁2，未改动其它对话监督。

| 研究线 | 完成的内层评估 | 冻结盲复核 | 内层冠军在匹配外层相对更强 paired-mean 历史版本的平均变化 |
| --- | ---: | ---: | ---: |
| v12 局部表格上下文/局部后验 | 36 | 27 | -0.0092430 |
| v13 官方FIT特征补全任务 | 36 | 21 | -0.0019893 |
| v14 专家输入敏感度 | 24 | 21 | -0.0029558 |
| v15 主项和交互项贡献表示 | 24 | 21 | -0.0195469 |

这里是同划分、本地历史模型的Time误差变化换算，Iron固定。不是官方成绩变化，也不是绝对综合分。开发分折已反复使用；原689确认未进入探索控制器。所有各阶段复核历史控制均逐位复现，无效能正向的新模型获准替换部署父版。本次没有新的合格提交ZIP。

晚间120组内层评估、90组冻结refit包括对照和重复角色，不是210个独立新模型。v14/v15各自inner和outer每60个表示提取任务为冻结官方FIT模型的派生计算，不是新增模型训练。

v15的12原输入控制完整训练和预测逐位复现v12；5模型工程检查、3实际短控制及3盲复核检查通过；6代表训练曲线和全部24内层/21外层指标已读取。重构误差降低、内层优于原输入都未转为超过更强历史模型的外层收益。实际策略回放与静态策略在这些小树上相同，不能声称策略带来了提升。模型探索限定结构和branch/batch/stop语法，不是完整论文或任意源码自研究。

新v16检验贡献坐标整体偏移这个未证实假说：主项减零参考值，交互项用 f(a,b)-f(a,0)-f(0,b)+f(0,0) 分离纯交互。两项代数检查通过，真实首任务六专家输出逐位复现、零参考严格为零；正在提取60组合法分折表示。模型源码已准备，等表示完成后按有限本地handoff测试、独立冻结，再最多24组实际内层评估。目前不能声称v16已经训练完成或改善。

仅借鉴表格上下文、任务式监督思想，没有使用官方TabPFN-2.5模型或任何外部预训练权重/数据。没有官方评分进入训练、轮次选择、策略reward或校准；无测试反推、RL、GPU租赁、收费API或自动比赛上传。

GitHub此前三次源码与聚合证据快进快照已核对远端：590c6648、b5020428、ada0a0a0222483c4dc3f30590144131485bdd71c。分支codex/tabular-context-evening-20261001。main HEAD/index/其它tracked dirty均保留。新增v16来源与检查将按同样隔离方式追加；是否完成以新的发布回执为准。


检查点之后的实测更新：v16表示提取60组已完成；模型5项工程检查及3个真实分折短对照通过后，独立冻结并开始训练。最近快照9组完成、0失败，本轮曾同时运行12个worker；这不是已完成的最终效能结论。源码与聚合证据第四次推送远端确认commit90fab84d6ee77a8f961a853cfc11b9a724f9f47a。


Post-checkpoint update22:32: v16 and v17 completed48 additional inner evaluations and42 blind refits (includes controls/duplicate roles, not90 independent models). Neither qualifies as new submission. v18 independently tested/frozen/launched; its24 maximum evaluations remain separate and incomplete at first snapshot8. Local paired controls preserved, no official score comparisons.
