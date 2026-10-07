# E235 exact-parent pair-graph Dream 复盘（2026-10-05）

这条线是首次把 E235 保存父模型作为三折严格锚点，交给模型在有限结构语法中选择 shared/split 拓扑及 iron/time 的特征交互边。语法包含 210 个官方输入特征对；每个图从头训练，未继承 supernet 或外部权重。每段 10 个独立图任务并行，10 worker × 2 torch threads，实际峰值观察为主进程加 10 个 D:\python\python.exe worker，共 20 个 worker 线程。共保存 180 个 checkpoint/prediction，另有 30 个 outer fresh-model checkpoint。

## 结果

| fold | 选中图 | inner 最佳 (iron,time) gain | outer (iron,time) gain | 决策 |
|---|---|---:|---:|---|
| dev0 | shared: gas_rate×air_speed; iron: air_volume×total_press_diff; time: lower_press_diff×furnace_throat_temp | (-0.0003844,-0.0001574) | (-0.00003339,-0.00029769) | 4 次失败后 stop |
| dev1 | split; iron: furnace_top_press×furnace_top_temp_avg; time: pig×coke_rate | (+0.0005484,-0.0001392) | (-0.00028124,-0.00024465) | 4 次失败后 stop |
| dev2 | shared: furnace_top_temp_avg×fuel_rate; iron: hot_air_press×pig; time: gas_rate×coke_rate | (+0.0002214,+0.0002873) | (-0.00048999,-0.00020900) | 4 次失败后 stop |

三折均未同时改善 iron 和 time，状态为 `COMPLETED_RESEARCH_ONLY_NO_GATE`，没有生成 ZIP，也没有官方分数。

## 原因判断

1. dev1/dev2 的 inner 正收益在 outer 反向，说明结构策略在有限 inner 查询上选择了折内偶然交互，未形成跨折稳定关系；这更像 inner-to-outer 结构过拟合，而不是 E235 父模型被突破。
2. 两个目标的 outer 都同时变差，说明当前 pair edge + fresh residual 机制没有找到可泛化的共同因果方向；不能靠把某一列单独改好来解释。
3. 这次仍使用小幅 parent-relative log correction，模型容量受到强收缩约束。前一轮审计估计 E235 residual 标准差约 0.045–0.049，而固定 correction cap 约为 0.006，仍只覆盖约一成量级。它可能压制了真实信号，但直接放大上限也会增加过拟合风险，因此下一步只能做一次带 fit-only 学习幅度和独立稳定性门的因果深化，不能扫幅度/seed/epoch。
4. 父源边界没有发现泄漏：selection/refit 的 fit/query 行索引互斥，outer 标签只在 main 评分；E235 saved parent 三折 maxdiff=0；没有测试标签、官方反馈或外部预训练。

这条结构族按约定停止；旧 W07 研究父、SUBSET80w15/20/30、E215/E216/E217/E397 的 Time-only 专家不重新混入。下一条只有在“fit-only 学习 correction 幅度 + 双目标稳定性”机制通过静态和同折边界检查后才值得运行。

实现边界：本次 0400 的失败图未真正写入跨 segment forbidden 集合，因此 branch 决策的去重策略没有生效；这不改变已保存图的 outer 负结果，但降低了结构空间覆盖效率。下一条可恢复版本必须先通过静态去重检查。
