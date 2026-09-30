# 可复现性说明

| 内容 | 是否逐位可复现 | 说明 |
|---|---|---|
| `code/assemble.py` 组装 → `result.csv` | **是**（任意机器） | 只做数组加载与加权平均，纯 numpy；已验证 sha256 与提交件相同 |
| `model/experts/pred_*.npz` | 是（字节冻结） | 提交时所用专家输出 |
| `model/mdv2_time.npz` | 是（字节冻结） | 冠军时长基线 |
| `code/train_experts.py` 重训专家 | **否** | 训练为随机过程；换机器实测 mean |Δ|≈0.234 s、max≈1.505 s；同机重跑早停轮数亦会变化 |
| 结果分数 96.5116 | 是（由权威路径产出完全相同的结果文件） | 评审按其环境跑 `run.py` 得到的 `result.csv` 与提交件逐位一致 |

## 复核建议（3 步）
1. `pip install -r requirements.txt`
2. `python run.py` → 打印 sha256
3. 与 `evidence/submitted_result.csv` 的 sha256（`1716f4ba…837a`）比对

## 已知限制
- 专家权重未以 `state_dict` 形式保存：本机复算发现同一 seed 的两次训练早停轮数不一致，
  无法产出与提交件对应的权重，故以**专家输出数组**作为"训练好的模型文件"交付，
  并同时提供完整训练代码（`code/train_experts.py`）作为"可复现训练脚本"。
- 若评审希望得到与提交件完全一致的结果，请使用权威路径（`run.py`）。
