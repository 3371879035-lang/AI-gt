from pathlib import Path
N=Path(r"D:\AI+钢铁5\复赛提交文档\AIC-2026-53177580-求放过-复赛-张一涵")
p=N/"AIC-2026-53177580-README.md"; t=p.read_text(encoding="utf-8")
add="""### 5) E235 暖专家从零重训（需要官方数据目录；约 3 分钟）

```bash
cd AIC-2026-53177580-代码工程/e235_warm_expert_train/research
python -X utf8 -B export_requested_e235.py train --data-dir <官方数据目录>
# 产出 research/user_requested_E235/MODEL_REPRODUCTION/（含新训练的 e235_model.joblib）
# 随后用该目录下的 run_requested_e235.py 推理，期望 result.csv sha256 = 0208ac203b37fc23…
```
实测：训练约 3 分钟；两次独立重训的模型文件哈希不同（55B84C4C… / D73DA5A5…，属正常），但产出的预测列逐字节一致（0208AC20…，时间列 max abs diff = 0）。
本子包内含训练前置（三折行外教师 parents_w07、暖启动权重 warm_experts、规范拟合缓存）与《README_训练说明.md》。
"""
if "E235 暖专家从零重训" not in t:
    t=t.rstrip()+chr(10)+chr(10)+add
if "e235_warm_expert_train" not in t:
    t=t.replace("│   ├─ iron_pipeline/","│   ├─ e235_warm_expert/（E235 暖专家：参数 + 推理复现）\n│   ├─ e235_warm_expert_train/（E235 从零重训：脚本 + 训练前置数据）\n│   ├─ iron_pipeline/",1)
p.write_text(t,encoding="utf-8")
print("README 已更新；含训练段:", "E235 暖专家从零重训" in t, "| 含训练目录:", "e235_warm_expert_train" in t)
