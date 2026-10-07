# V9/V10/V11 程序 Dream 溯源审计（只读）

审计时间：2026-10-05（北京时间）。本审计未启动训练、未访问其他项目、未打印逐行数据或标签。

## 结论

**严格研究/提交门：INVALID，三版均不得生成 ZIP。** 原因有两层：

1. `gpu_feature_program_dream_v9.py`、v10、v11 的 `main()` 直接加载完整 `dataset.npz`，其中同时含有 `X` 与 `y`（2754×2）。它随后把 `Y[vi]` 留在云端主进程用于 outer 评分，并把 `Y[ti]` 传给最终 outer worker。`FREEZE.json` 的 `outer_valid_labels_in_workers:false` 只说明 worker 参数列表没有显式传入 `Y[vi]`；不能证明 outer/query 标签在物理上不存在。按本任务“outer truth 物理缺席 teacher/worker/optimizer/refit/inference”的合同，云端包不合格。该发现不是把 outer 标签说成已参与优化：审计没有证据表明 v9 在 outer 打分前用 `Y[vi]` 更新 policy；问题是物理上传与内存可见性已经无法满足严格门。
2. v10 和 v11 另外使用跨 dev 汇总的 replay pool。v9 pool 48 条，来源 dev0/1/2 各16；v10 pool 96 条，来源各32。v10/v11 的 `PROGRAM_POOL` 在 `main()` 一次加载后，`run_dev(0/1/2)` 都从同一个全局池取 top seed/mutation。于是 dev0 的结构可由 dev1/2 的 inner label reward 影响，且 dev1/2 的 outer rows 在 dev0 的 outer-train 集合中；这不是独立 outer fold 的合法反馈回放。必须按 dev 隔离 pool，或只用同一 outer-train 内的 inner feedback。

## 父预测范围核对

`gpu_ctes_inputs/dev{0,1,2}.npz` 的成员范围与已保存 `pair_graph_20_causal_v1/.../parent_capsules/dev*.npz` 逐数组一致：

- `a` 与 `b` 不相交，且并集等于 `ti`；`ti` 与 `vi` 不相交。
- dev0 为 `a=1100,b=276,ti=1376,vi=689`；dev1/dev2 为 `a=1101,b=276,ti=1377,vi=688`。
- `pa`/`pb` 对应 inner selection fit/hold，`pt`/`pv` 对应 outer train/valid parent predictions。
- 该父预测 capsule 与 source 中的同名 parent capsule 数组逐位一致；不能据此证明 `pa/pb` 的所有生成训练状态仍可独立重建，但成员边界本身没有发现错配。

## 版本判断

| 版本 | 模型是否生成表达式程序 | 父/inner 范围 | outer truth 物理缺席 | replay 隔离 | 严格状态 |
|---|---|---|---|---|---|
| v9 | 是，4 类 86 个操作的三 token grammar | 通过成员边界核对 | **未通过**：完整 `y` 在云端 dataset/main | 单 dev 内现场 pool，无跨 dev pool | INVALID |
| v10 | 是，基于 v9 pool 变异 | 通过成员边界核对 | **未通过** | **未通过**：全局 V9 pool 跨 dev | INVALID |
| v11 | 是，扩展到 149 个操作并交叉/变异 | 通过成员边界核对 | **未通过** | **未通过**：全局 V10 pool 跨 dev | INVALID |

v9-v11 都是“模型生成有界特征程序”的实现证据，不是无限制的模型自发发明；但这份审计只判断数据合同与溯源，不评价得分。

## 修复条件

要使下一版可审计，必须：

1. 云端只上传 `X` 的 fit/query 分片、父预测、行索引和 fit-only labels；outer `Y[vi]` 不上传、不写入远端 `dataset.npz`、不进入 worker 或 optimizer。outer 评分移回本地，或由只接收冻结候选预测的本地 scorer 完成。
2. 每个 dev 单独保存 replay pool；pool 只能由该 dev 的 inner-held feedback 产生。不得将其他 dev 的 reward、program、policy logits 直接作为当前 dev seed，除非重新证明这些信息只来自当前 outer-train 集合且不含当前 outer-valid 行。
3. 在新的 `FREEZE` 中分别记录 `dataset_fit_only_sha256`、`query_features_sha256`、`outer_labels_absent=true` 的可验证构造，而不是仅写 `outer_valid_labels_in_workers=false`。

附：机器可读事实见 `METADATA_FACTS.json`。完整 dataset 的文件哈希只作为 provenance 记录，审计过程未读取或输出任何逐行数值。
