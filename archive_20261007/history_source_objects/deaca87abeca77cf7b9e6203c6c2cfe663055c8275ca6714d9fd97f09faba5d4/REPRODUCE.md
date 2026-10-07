# 复现说明（REPRODUCE）— AIC-2026-53177580

> 目标：从本材料中的代码与模型文件出发，在**纯 CPU、离线**环境下，逐字节复现排行榜最高分结果（96.5146）。

## 0. 结果指纹

| 对象 | sha256 |
|---|---|
| 排行榜提交 zip | `a0ce055e2491d85ee1b7bc9029e36401bda9f284b4ee566b9a651da2c1deca1c` |
| 内层 result.csv（最高分结果） | `bab16175ba0dc8e921c55b65537e17e66aaf0c144f77b51f935f4cab51c0eb28` |
| 冻结铁列 `03_数据/e235_iron.txt` | `49b287688a3368c2ade7362e5c6d3ee3b4495a0bdd4276aa2b80bdec25b7ae45` |
| 141 专家时间预测 `experts_full_time.npz` | `8330da7e900712216e55ebff9998d1360a0e8f49c41af7a1c053a5be9fe1524d` |
| 铁模型 `02_模型文件/iron/pipeline.joblib` | `6c37889fb275f607567b8b98426a29e8fdb103d13af5d1a465d6af3ab3bd7a5f` |

## 1. 环境

```
python -m pip install -r AIC-2026-53177580-requirements.txt
```
纯 CPU、无需联网、无需 GPU。官方复现包标注 Python 3.13.5；本材料已在 Python 3.14.3 上验证。

## 2. 复现步骤

```bash
# 第 1 步：时间列重建 + 组装（约 10 秒）
python 01_算法代码/time_pipeline/reproduce_result.py
# 期望输出：
#   result.csv sha256: bab16175ba0dc8e921c55b65537e17e66aaf0c144f77b51f935f4cab51c0eb28
#   与官方最高分(96.5146)提交逐字节一致: True

# 第 2 步（可选）：铁列重建
cd 01_算法代码/iron_pipeline
python run.py predict --data-dir ../../03_数据 --model-dir ../../02_模型文件/iron --out-dir ../../_repro_iron
# 期望：与 03_数据/e235_iron.txt 最大差 3e-10（浮点级，10 位小数输出后 322 行中个别行差 1 个最低位）

# 第 3 步：校验
cd ../.. && python 01_算法代码/validate/validate_submission.py
# 期望：表头正确 True / 行数 322 True / id 顺序 True / 有限 True / 正数 True / 铁列一致 True / 官方最高分 True
```

## 3. 时间列的精确公式（可独立复算）

```
A141 = experts_full_time.npz["pool"]                     # (141, 322) 自训专家时间预测
A40  = stack(poolT/t_500001.npy .. t_500040.npy)         # (40, 322) 自训专家时间预测
pool = median( vstack([A141, A40]) , axis=0 )            # 181 专家逐行中位数
pool = pool - (pool.mean() - e235_t.mean())              # 水平对齐（不使用任何标签）
t    = 0.70 * e235_t + 0.30 * pool                       # e235_t = 冻结 E235 时间列
t    = t - (t.mean() - 126.24783052173914)               # 目标均值平移
输出 = "%.10f" % t，id 顺序 = sample_ids.json 顺序
```

## 4. 复现记录（本次生成材料时实测）

| 项目 | 结果 |
|---|---|
| `reproduce_result.py` 输出 sha256 | `bab16175ba0dc8e921c55b65537e17e66aaf0c144f77b51f935f4cab51c0eb28` |
| 与排行榜提交逐字节一致 | **True** |
| 与 zip 内 result.csv 一致 | **True** |
| 铁列重建（V20Y）最大偏差 | 3.0e-10 |
| 校验脚本 | 全部通过 |

## 5. 确定性

- 全部步骤为确定性计算（中位数、加权平均、定点格式），无随机数、无训练过程参与最终结果生成；
- 铁列由冻结文件 `e235_iron.txt` 提供，保证逐字节一致；`run.py predict` 仅作为铁侧可复现性证据（最大偏差 3e-10）。
## 6. 从零训练复现（2026-10-05 在干净虚拟环境实测）

测试环境：全新 venv（Python 3.14.3）+ 仅安装 `AIC-2026-53177580-requirements.txt` 中的固定版本；数据取自干净解压后的本材料。

```bash
cd 01_算法代码/iron_pipeline
python run.py train  --data-dir ../../03_数据 --model-dir ../../cold_model            # 46 秒
python run.py predict --data-dir ../../03_数据 --model-dir ../../cold_model --out-dir ../../cold_iron_out   # 2.3 秒
cd ../.. && python 01_算法代码/time_pipeline/reproduce_result.py                        # 0.3 秒
```

实测结果：

| 路径 | 与提交铁列/结果的差异 |
|---|---|
| 冷训练模型推理（train → predict） | 与冻结铁列 **max abs diff = 0**（322 行全部一致到 10 位小数） |
| 用冷训练铁列 + 时间列公式重新组装 | result.csv sha256 = `bab16175ba0dc8e921c55b65537e17e66aaf0c144f77b51f935f4cab51c0eb28`，**与榜面提交逐字节一致** |
| 随包 joblib 模型推理 | 与冻结铁列 max abs diff = 3.0e-10（21 行在第 10 位小数差 1） |

结论：**从官方训练数据出发的完整冷训练路径同样能逐字节复现榜面提交**；随包模型（joblib）为训练环境不同的历史产物，差异仅在小数第 10 位。

### 6.1 输出目录约定

`run.py` 拒绝覆盖已存在的输出目录（安全设计）。若出现 `FileExistsError`，请换用不存在的 `--out-dir` 名称；本包内的 `reproduced/`、`_repro_iron/` 为示例输出，不应作为输出目录。

