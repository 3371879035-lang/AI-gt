# V7 raw-feature residual Dream 反思（2026-10-05）

V7 使用官方 22 个字段的 fit-local 标准化、相邻差分、平方和混合表示，学习父模型 log residual；16 个有限结构由每段 inner 双目标 reward 驱动，三折 outer 盲评，10×2=20 线程 GPU 运行。

outer gains:
- dev0 `[-0.016425695510406166, -0.015712950048555017]`
- dev1 `[-0.01574017643819829, -0.016435548721140954]`
- dev2 `[-0.01643066740217932, -0.014150336921046218]`

三折双目标全部大幅负，未生成 ZIP。相对 V5/V6 的近零或小幅变化，这表明 raw-feature residual 不是稳定的新信息源：内层残差拟合在 outer 分布下发生尺度/分布失稳；原始差分和平方扩展增加了方差，父锚点的固定 residual scale 仍不足以控制外层漂移。结论不是“模型未训练够”，而是当前表示族的跨折因果稳定性不足。

V7 代码实现了真实的每段 policy_logits 更新并保存 state，但这仍是有限在线策略；真正 Dream-RSI 的 exact replay→policy→new online tree 已另存于 dream_replay_v1，下一轮应基于 replay policy 选择全新表示族，而不是继续扩大 raw residual。