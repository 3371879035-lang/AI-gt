from pathlib import Path
R=Path(r"D:\AI+钢铁5\复赛提交文档")
# README：第四节替换为"含专家重训的完整从零复现"
p=R/"AIC-2026-53177580-README.md"; t=p.read_text(encoding="utf-8")
add='''

## 四之三、时间专家从零重训（181 个，已验证逐位一致）

```bash
python 01_算法代码/time_pipeline/重训专家/retrain_all_experts.py --workers 16    # 约 8 分钟（16 并行）
python 01_算法代码/validate/verify_full_scratch.py . ./cold_iron_out ./_retrain_all
```
实测（干净环境、从官方训练数据从零训练）：**181/181 个专家预测与随包冻结预测逐位一致（max abs diff = 0.0）**，耗时 497 秒；
再用【冷训练铁模型 + 全量重训专家池】重新组装，结果 sha256 仍为 `bab16175…`，**与榜面提交逐字节一致**。
逐专家明细见 `04_复现说明与审计/时间专家重训报告_RETRAIN_REPORT.json`。
'''
t=t.rstrip()+"\n"+add
p.write_text(t,encoding="utf-8")
# COMPLIANCE：更新第 2 条风险
p2=R/"04_复现说明与审计/COMPLIANCE.md"; t2=p2.read_text(encoding="utf-8")
old="2. **权重族由多次榜面提交中选出**"
new="2. **时间专家重训已闭环**：材料内 `01_算法代码/time_pipeline/重训专家/` 提供相对路径重训脚本，实测 181/181 个专家逐位复现（max abs diff = 0.0，497 秒，16 并行），并可配合冷训练铁模型完成全量从零复现（结果与榜面逐字节一致）。原历史脚本（含旧绝对路径）已移入 `历史训练脚本/` 并在其 README 中标注为仅追溯用途。\n3. **权重族由多次榜面提交中选出**"
t2=t2.replace(old,new,1)
p2.write_text(t2,encoding="utf-8")
# 对照表：追加一行
p3=R/"AIC-2026-53177580-提交要求对照表.md"; t3=p3.read_text(encoding="utf-8")
t3=t3.rstrip()+"\n\n## 九、时间专家从零重训（2026-10-06 追加验证）\n\n| 项目 | 结果 |\n|---|---|\n| 脚本 | `01_算法代码/time_pipeline/重训专家/retrain_all_experts.py`（相对路径、离线、CPU） |\n| 规模 | 141 个 cfgpool/xpool 专家 + 40 个 poolT 专家 = 181 |\n| 实测 | 181/181 逐位一致 max abs diff = 0.0，总耗时 497 秒（16 并行） |\n| 全量从零组装 | 冷训练铁模型 + 全量重训专家池 → sha256 `bab16175…`，与榜面逐字节一致 |\n| 证据 | `04_复现说明与审计/时间专家重训报告_RETRAIN_REPORT.json` |\n"
p3.write_text(t3,encoding="utf-8")
print("文档已更新")
