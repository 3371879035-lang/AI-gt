# 时间专家从零重训（相对路径、离线、CPU）

本目录可在**全新环境中**从官方训练数据从零重训全部时间专家，并逐位复现随包的冻结预测。

## 一键全量重训（181 个专家）

```bash
python retrain_all_experts.py --workers 16
# 默认: 数据 <作品根>/../官方数据（可用 --data-dir 指定），输出 <作品根>/_retrain_all/
# 产出: 每个专家一个 .npy（322 行时间预测） + RETRAIN_REPORT.json（逐专家 max|Δ| 与总结论）
```
实测（16 并行，两次独立运行）：**181/181 逐位一致，max|Δ| = 0.0；总耗时 497 秒与 601 秒**（约 8–10 分钟，视机器而定）。

## 单个专家

```bash
python train_time_expert.py --family cfgpool --variant c10 --seed 340001 --out out.npy   # 约 15–30 秒
python train_time_expert.py --family xpool   --variant x1  --seed <seed> --out out.npy
python train_time_expert.py --family poolT   --seed 500001 --out out.npy                 # recipe + inner_fraction=0.3
```

## 家族与配置来源（与历史脚本一致）

| 家族 | 数量 | 配置 | 模型 |
|---|---|---|---|
| cfgpool（c1..c14, d1..d6, e1..e6, o1） | 101 | recipe + CFG[variant] | distribution_x.py |
| xpool（x1..x8） | 24 | recipe + inner_fraction=0.3 + VAR[variant] | distribution_x.py |
| poolT（seed 500001..500040） | 40 | recipe + inner_fraction=0.3 | distribution_x.py |

训练/推理的随机种子、配方与历史一致，因此结果可逐位复现；`data_io.py` 负责数据读取（只读训练集标签，测试集不读标签）。

## 全量从零校验

```bash
# 1) 铁侧冷训练 + 推理（见 ../../iron_pipeline/run.py）
# 2) 本目录全量重训
python ../重训专家/retrain_all_experts.py --workers 16
# 3) 交叉校验
python ../../validate/verify_full_scratch.py <作品根目录> <冷训练铁输出目录> <专家重训目录>
```
期望输出：`与榜面提交逐字节一致: True`。