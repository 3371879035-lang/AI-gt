Current lifecycle (2026-10-03 Beijing): numerical contracts passed after F-order repair; both exact saved refits were replayed and bounded forensic execution completed. See REAL_FORENSIC_REPORT.json and reviews/CP_HEAD_FORENSIC_RESULT_ROOT_REVIEW.json. The original DEFERRED_RESOURCE discussion below is a historical source-delivery timepoint. Improved frozen-basis fit risk is not a generalization result or candidate.

本工具仅为旧 E250 真正序列化 refit 模型的训练信息优化诊断。它不是新候选、honest 泛化、学习标签新来源、官方收益或新结构训练。

本次交付授权只包括实现和合成工程 contracts。真实数据取证尚未获准执行。head_forensic.py 默认不执行；只有 root 亲读源码后另行明确授权，才可使用其真实入口。命令行 flag 本身不构成授权。

旧 selection checkpoint没有单独序列化。本工具不会伪造它，所测行边界是旧 job 的 train_idx，也就是原 refit FIT。历史 selection-valid 行在这一步属于原 refit FIT；工具不单独读取 selection query labels，不能把此取证当旧 selection-fit 或留出评价。

所有输入都来自 job 绑定的原冻结源码、旧 dataset/protocol 和原 parent predictions 中的索引。只解码 train_idx 对应的 y.npy 行。不会打开带 outer truth 的 artifacts/predictions.npz，也不会保存 rowwise标签／预测或拟合后模型。无 parent预测参与拟合，原 E250 是 direct图。

两个旧源文件逐字复制到 source_replay，并验证原 SHA256。replay_loader不更改 sys.path，不替换 sys.modules['model_common']；仅在该 copied TensorANOVA模块的私有 builtins 中把 model_common导入定向到同一个 copied依赖。图和依赖注册于私有模块名，保持旧目录只读。

真实入口会依序核验：原 job/result/source/model SHA256与原曲线、原 refit row order和protocol、serialized preprocessing/category/anchor/mask、yc/ys，再用原模型的 float32 graph重放原 whole-refit train metrics。所有边界通过后才展开旧 bias/main_w/factor_coeff线性头。

fixed basis保留原字段、rank8、二／三阶、GELU/tanh内部权重及原float32函数中间值。读出列移入normalizer后的float64线性化改变浮点求和顺序，因此旧head的float64线性化与原torch32服务误差显式报告，最大物理误差超过1e-3即停止。证书是同固定feature空间的理想读出，不能当原float32 checkpoint逐位重现。

LP使用无penalty物理WMAPE（每目标除以同fit真实总量），只作machine-precision numerical rank预条件化，不按标签／结果选择rank。保留primal/dual、约束、stationarity、complementarity、rank/reconstruction/backmapping、coefficient norm及物理单位验证。对新头还会通过原float32计算图量化serving误差并恢复原head；不保存新checkpoint。大系数导致的数值不稳不能包装成可服务收益。

资源门槛是available RAM至少5.9 GiB，采样估计至少2逻辑核余量。run_contracts和真实入口在导入torch/scipy之前各检查一次；不足立即写DEFERRED_RESOURCE，不重试等待或干涉其他任务。数学库均单线程。CPU采样不等于资源预留。

本次资源检查RAM为5.7711 GiB，低于5.9 GiB，故数值contracts未启动。6个Python文件AST语法检查完成；ENGINEERING_STATUS.json是真实状态。不能称工程contracts通过，更不能称实际优化gap已测。未来可以先按root授权在满足资源时运行run_contracts，再独立授权real forensic；两者结果必须分别记录。

SOURCE_PLAN.json绑定本工具／copied源字节和原历史result/job/curves，并明确旧model digest仍只为expected值：本次没有加载或校验真实model文件。报告不记录实际gap。全部新增只在本head_forensic目录，已完成的上层audit没有修改。
