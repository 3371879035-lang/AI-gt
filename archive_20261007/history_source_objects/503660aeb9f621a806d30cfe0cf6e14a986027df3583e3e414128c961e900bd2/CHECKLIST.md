# 赛题要求 ↔ 本包对照

| 赛题要求（复赛/半决赛提交内容） | 本包对应文件 |
|---|---|
| 算法代码：数据读取 | `code/data_io.py`（官方 CSV 读取、特征名定义） |
| 算法代码：特征构建 | `code/recipe.json` 的 `input_features` + `code/distribution.py` 内的成对交互构造 |
| 算法代码：模型训练 | `code/train_experts.py` + `code/distribution.py` |
| 算法代码：模型加载 | `code/assemble.py`（加载 `model/` 下的模型输出/基线） |
| 算法代码：预测推理 | `code/assemble.py` → 写出 `result.csv` |
| 模型文件：训练好的模型参数文件 | `model/experts/pred_*.npz`、`model/mdv2_time.npz`、`model/champion_iron.csv` |
| 或：可复现训练脚本 | `code/train_experts.py`（附随机性说明） |
| README：运行环境/依赖/运行命令/输入输出结构 | `README.md`、`requirements.txt`、`docs/REPRODUCIBILITY.md` |
| 提交材料可读取、可解压、可运行 | 已在本机与干净目录中演练（见 `docs/REPRODUCIBILITY.md`） |
| 结果文件固定命名 result.csv | `run.py` 输出 `result.csv`；`evidence/submitted_result.csv` 为提交原件 |
| 离线可运行、无外部预训练权重、无外部数据 | 满足（仅用赛题数据 + 本队自有产物） |
| 单样本推理 ≤1s、全量 ≤30min | 组装 <1s |
