# V9 feature-program Dream 反思（2026-10-05）

V9 首次让 policy 生成三步特征程序，而不是从固定完整网络菜单选择。动作语法包含 `raw(j)`, `diff(i,j)`, `ratio(i,j)`, `log(j)`；每段按 inner 双目标反馈更新 token logits，保存 program、policy logits、previous reward、checkpoint/optimizer/RNG。三折均真实完成四段。

选出的程序和 outer gains：
- dev0 `log(1), raw(2), raw(3)`：`[-3.0596049327522024e-05, -1.723688520852091e-04]`
- dev1 `diff(15,16), log(9), ratio(17,18)`：`[-3.46282113649482e-05, +1.6942562275794326e-05]`
- dev2 `diff(6,7), diff(20,21), diff(10,11)`：`[+7.10684936927955e-05, -8.710264990767491e-06]`

模型确实生成了未预先列出的组合程序，但跨折没有 dual-positive gate，未生成 ZIP。结果说明表达式程序对 iron/time 存在分工信号，却受折间分布差异影响；当前 token policy 只做单轮 online 更新，还未把这些程序的结构关系做 crossover/mutation replay，也未学习“同时双目标”的程序组合。

下一轮从 V9 实际程序树构造 exact replay world，允许只对已出现表达式做交叉/变异，奖励使用 `min(iron_gain,time_gain)`，并加入双目标一致性约束；任何新程序仍需在真实 fit-only worker 和三折 outer blind 复核后才可考虑候选。