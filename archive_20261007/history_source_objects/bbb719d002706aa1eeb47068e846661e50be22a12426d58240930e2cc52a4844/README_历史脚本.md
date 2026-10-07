# 历史训练脚本（仅供追溯，不参与材料复现路径）

本目录内脚本是当年训练专家族时使用的历史版本，引用了当时的绝对路径
（如 Z:/...、D:\AI+钢铁1\...、D:\AI+钢铁2\...），在全新目录中不能直接运行。

材料中真正可运行、且已端到端验证的复现路径：
- ../reproduce_result.py —— 用随包冻结的专家预测与冻结时间列，0.3 秒重建榜面 result.csv（逐字节一致）；
- ../../iron_pipeline/run.py train|predict —— 铁次模型从官方训练数据冷训练 + 推理（与提交铁列 max abs diff = 0）。

| 文件 | 用途 |
|---|---|
| train_x.py | 当时训练 141 个分布神经专家的入口（含旧绝对路径） |
| distribution_x.py | 专家模型定义（加性骨干 + 乘积交互 + 分位数头） |
| train_cfg.py | 训练配置读写辅助 |
| e235_blend_build.py / build_e235blend.py | 当时构建 E235 x 专家中位数混合票（含旧绝对路径） |
| assemble_pool141.py | 当时把 141 专家时间预测聚合成 result.csv（依赖同级 inputs/ 目录） |

专家配方见上一层 recipe.json；如需在新环境从零重训专家族，按该配方与 distribution_x.py 的模型定义，
把数据路径改为官方数据目录、输出改为本地目录即可。单个专家训练约 10~20 秒（CPU）。