# 方法、公式与来源链

## 公式
```
pred_tap_time_len = 0.5 * MDV2_time + 0.5 * mean_k( expert_k.time )            # k = 6 个专家
pred_tap_iron     = champion_iron                                            # 逐位未改
```
- `MDV2_time`：`model/mdv2_time.npz`。它是本队 96.5067 冠军提交的时长基线（历史 MDV2 流程在全量训练集上的时长预测）。
- `expert_k.time`：`model/experts/pred_<seed>.npz` 的第 2 列。
- `champion_iron`：`model/champion_iron.csv` 的 `pred_tap_iron` 列（来自本队 96.5067 提交件，字节副本）。

## 来源链（全部为本队自有产物，无外部数据）
1. 冠军 ProductAugmented_322（官方 96.5067）= `0.5*MDV2 + 0.5*mean(专家 260927,260928)`；
2. 本次提交在其基础上把专家数从 2 扩到 6（新增 260931–260934，同一 recipe 同一种子策略），
   即 `0.5*MDV2 + 0.5*mean(6 个专家)`；
3. 铁水列与 96.5067 提交件完全一致（已断言逐位相等）。

## 为什么加种子
6 个专家在 322 个测试样本上的时长预测标准差：均值 0.487 s（相对 126 s 均值 0.385%）。
把专家平均从 2 个扩到 6 个，可把专家项的噪声从 ~0.344 s 降到 ~0.199 s。
线上实测：时长 WMAPE 0.034810 → 0.034711，总分 96.5067 → 96.5116（+0.0049）。
