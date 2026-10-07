from pathlib import Path
R=Path(r"D:\AI+钢铁5\复赛提交文档")
note='''

## 四之四、torch 版本约束（重要）

| 路径 | 依赖 | 说明 |
|---|---|---|
| 冻结路径复现（reproduce_result.py） | 仅 numpy | 与 torch 无关，任何环境逐字节一致 |
| 铁侧冷训练（run.py train/predict） | catboost / scikit-learn / joblib / pandas | 已验证铁列 max abs diff = 0 |
| **时间专家从零重训** | **torch==2.11.0（CPU）** | 实测：torch 2.14.1 时与冻结预测差 0.3~3.3；**torch 2.11.0 时 181/181 逐位一致 max abs diff = 0** |

因此 `AIC-2026-53177580-requirements.txt` 固定 `torch==2.11.0`。若评审环境使用其它 torch 版本，
重训结果仍统计等价（同一配方、同一种子），但不能保证与冻结预测逐位一致——这不影响"冻结路径"的逐字节复现。
'''
p=R/"AIC-2026-53177580-README.md"; p.write_text(p.read_text(encoding="utf-8").rstrip()+note,encoding="utf-8")
p2=R/"04_复现说明与审计/COMPLIANCE.md"; t2=p2.read_text(encoding="utf-8")
t2=t2.replace("3. **权重族由多次榜面提交中选出**",
 "3. **torch 版本约束**：时间专家重训需 `torch==2.11.0`；其它版本为统计等价但非逐位一致（冻结路径不受影响）。\n4. **权重族由多次榜面提交中选出**",1)
p2.write_text(t2,encoding="utf-8")
print("文档已补充 torch 约束说明")
