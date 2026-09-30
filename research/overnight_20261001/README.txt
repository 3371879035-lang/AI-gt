2026年10月1日高炉结构研究，授权截止北京时间10:00

当前为持续进行的研究，不是新官方获胜模型。使用2754行训练数据，322行官方测试标签不进入研究。数据/原始标签/行级预测/模型权重不在本次新增GitHub提交内。真实数据版本的官方来源凭证仍需完整核对，不能靠成绩或复现SHA认证合规。

首次9个模型机制（每机制1seed，3历史开发fold）已完成，另完成3折W07b基准重建。所有结果仅本地，三个fold已被历史使用，不能称独立新世界或未触碰确认。
首批PC同checkpoint K3比K0的三折都改善，但整体约落后T2 0.93-1.03分；深挖目标能量几何，不继续堆层数。父残差PC与条件密度多数选择epoch0，不把父回退/浮点误差当进步。低秩三变量输入因子暂未改善，保留负结果。下一批target common/contrast变换及缩放控制已入队。

探索机制：Codex读取实际反馈设计并实现新实验；exploration.py把显式policy变为可变预算/排序对象，用历史可见前缀生成有限edit候选、后缀回放，不看未知支线收益。当前只有本任务一棵有限历史树，策略优越性证据不足时保留原policy。RRSI采用因果history、edit budget、stall/pivot、novelty、critic以及Attention/独立起点保护预算。这是适配实现，不冒称完整论文、多独立世界验证或训练模型自己写Python。

runner.py负责实时CPU/RAM的多个独立进程，job绑定冻结源代码/data/protocol/父recipe/hash。worker仅内层选epoch，outer固定轮数重新训练后评分；模型保存加载一致。baseline_protocol.py核验真七网络T2嵌套缓存，W07b在当前训练子集内重建19唯一成员和3折OOF校准，不用全数据固定校准常数或部署权重预测留出。

入口：
D:\python\python.exe -X utf8 -B research\overnight_20261001\runner.py snapshot
D:\python\python.exe -X utf8 -B research\overnight_20261001\exploration.py update --root D:\AI+钢铁\research\overnight_20261001
D:\python\python.exe -X utf8 -B research\overnight_20261001\summarize.py
D:\python\python.exe -X utf8 -B -m pytest research\overnight_20261001\tests -q

55项相关测试通过，包括真实小规模训练、合法训练侧统计、K同权消融、目标变换可逆和模型恢复。
工程测试通过不等于学习有效或组委会批准。首批双目标Time标量记账错误由exploration读取冻结job权重与*_full做内存投影、保留原records和投影哈希；新worker已直接记录正确weighted指标，未改变已有模型/预测。

半小时心跳 dream-rsi-2 已授权至10:00，09:00冻结候选、09:30不新开训练、10:00停止并写最终报告。只用GPT-6.1 Sol派新子代理，不派Astra、不交接Dot。不租GPU/收费API/使用RL，不自动上传比赛。官方已知最佳96.513只归档，不用于训练、奖励或结果校准。保留前任务脏文件/主index，使用独立index发布源码与聚合证据到codex/overnight-20261001。
