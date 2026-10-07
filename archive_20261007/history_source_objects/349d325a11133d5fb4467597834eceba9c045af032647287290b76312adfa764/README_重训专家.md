# 181 个时长专家：训练参数与可复现训练脚本

本目录提供完整训练与参数加载代码。正式参数位于作品根目录的 `AIC-2026-53177580-模型文件与运行环境/time/weights/`：181 个 `.pt` 与 `MODEL_MANIFEST.json`。每个 `.pt` 保存训练后的网络 state_dict、训练集拟合的 float64 标准化参数、特征顺序、配方、种子、训练步数及输入/源代码哈希，不以历史 322 行预测数组代替模型。

`.npz/.npy` 是另行保留的冻结预测缓存，用于历史重放或训练结果验收；它们不是模型权重。固定结构、种子、配方和融合系数是配置，网络权重由训练数据拟合。参数加载不重新拟合、不读取测试标签。

## 全量重训并导出参数

从本目录执行，替换官方数据目录和输出位置：

```bash
python retrain_all_experts.py --data-dir "<官方数据目录>" --work "<新的预测输出目录>" --model-dir "<新的参数输出目录>" --workers 8
```

产出每个专家的 322 行预测 `.npy`、181 个对应 `.pt`、参数目录中的 `MODEL_MANIFEST.json`、预测目录中的 `RETRAIN_REPORT.json`。清单使用相对参数路径，绑定成员身份、实际配方、训练数据与源代码哈希。不一致或训练失败时退出码非零。并行数可按 CPU/RAM 调整；每个训练进程内部使用单线程。

## 直接加载全部参数推理

```bash
python predict_all_experts.py --data-dir "<官方测试数据目录>" --model-dir "../../../AIC-2026-53177580-模型文件与运行环境/time/weights" --work "<新的预测输出目录>"
```

只加载冻结参数及可见测试输入；不读取训练标签或参考预测缓存。根据 `expert_keys.json` 固定成员顺序，输出 181 个 `.npy` 和 `PREDICT_WEIGHTS_REPORT.json`。最终提交应通过作品根 README 的 `reproduce_end_to_end.py --mode weights` 组装，不单独提交专家输出。

## 单个专家训练并保存参数

```bash
python train_time_expert.py --data-dir "<官方数据目录>" --family cfgpool --variant c10 --seed 340001 --out out.npy --model-out out.pt
python train_time_expert.py --data-dir "<官方数据目录>" --family poolT --seed 500001 --out out.npy --model-out out.pt
```

省略 `--model-out` 时保留原来只输出预测的行为。训练的 inner split 选定迭代轮数后，以全部官方训练样本 refit；输入与目标边界见 `data_io.py`。

## 冻结成员来源

| 家族 | 实际成员数 | 配置来源 |
|---|---:|---|
| cfgpool | 117 | recipe.json + CFGPOOL[variant] |
| xpool | 24 | recipe.json + inner_fraction=0.3 + XPOOL[variant] |
| poolT | 40 | recipe.json + inner_fraction=0.3，seed 500001..500040 |

141 个 cfgpool/xpool 的成员顺序来自 `expert_keys.json`，再追加 40 个 poolT，共 181 个。不要自行增删成员或以新训练配置替换冻结配方。E235 暖专家训练与 Iron 训练是独立链路，入口详见作品根 README。
