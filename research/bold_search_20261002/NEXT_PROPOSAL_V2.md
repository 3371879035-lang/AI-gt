# 首轮负结果后的实质转向

来源：已完成27内层任务、15冻结盲refit，Gaussian真实历史控制全部逐位同；见FEEDBACK_REVIEW.json及其结果hash。没有运行失败，也没有新冠军或可提交ZIP。

共享成员+分段表示相对弱single控制+1.055876142、相对实际T2 -0.407014295，三个fold均负。选择25/40/45epoch，但250epoch训练约98.8而selection95.4–95.65，不能继续用加深/延长训练解释进步。改变为GrowNet式函数逐阶段生长，再通过全局纠正联合改旧弱网络；保留合法FIT函数先验起点与stagewise控制。只用inner选择生长阶段。

RFM diagonal相对弱fixed控制+0.337805649、相对T2 -1.463540492，全PSD大多未超过初次拟合；train约99.8、selection94.2–94.8。下一条改AGOP监督来源：各subteacher在其自己的支持子集递归推进，不见对应held FIT样本；聚合其held梯度学习最终度量，并比较task-specific geometry。这不是换ridge或seed。该假说尚未证实，不称已找到瓶颈根因。

稳健Student-t/Time-only均未超旧Gaussian控制，原单位decoded WMAPE是尚未训练的不同目标机制，保留一次真正机制检验，而不是重跑两条失败likelihood。

新代码在独立子阶段冻结，父阶段源码不再编辑。各fold控制和own inner graph/阶段/epoch必须先冻结再outer，official/outer/原689不进策略。相同数据反复使用仍是开发诊断。真实Bayesian有限结构选取及已测树回放存在，尚无策略自身提高搜索效果的独立证明。
