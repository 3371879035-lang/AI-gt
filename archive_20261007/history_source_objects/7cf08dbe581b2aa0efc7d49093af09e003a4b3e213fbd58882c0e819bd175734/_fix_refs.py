from pathlib import Path
R=Path(r"D:\AI+钢铁5\复赛提交文档")
# COMPLIANCE.md 修正
p=R/"04_复现说明与审计/COMPLIANCE.md"; t=p.read_text(encoding="utf-8")
t=t.replace("- `V20Y_OFFICIAL_SCORE.json`：铁/时长 WMAPE 与总分的官方回执记录；",
            "- `当前最高分_证据.json`：当前最高分 96.5146 的证据索引（含榜面上下文与两个哈希）；\n- `历史_V20Y_96.4786_OFFICIAL_SCORE.json`：更早的 V20Y 版本（96.4786）官方回执，属历史材料；")
t=t.replace("- `V20Y_RELEASE_MANIFEST.json`、`V20Y_CODE_SHA256.json`、`V20Y_DELIVERY_VERIFIED.json`：代码与模型哈希清单；",
            "- `V20Y_CODE_SHA256.json`（现行代码哈希清单）、`历史_V20Y_RELEASE_MANIFEST.json`、`历史_V20Y_DELIVERY_VERIFIED.json`（均为历史版本材料）；")
t=t.replace("| 铁侧模型自训练 | V20Y_OFFICIAL_SCORE.json、TRAIN.json |",
            "| 铁侧模型自训练 | 历史_V20Y_96.4786_OFFICIAL_SCORE.json、TRAIN.json |")
old_risk="1. **铁列非常量级可重建**：用随附模型重新推理得到的铁列，与提交所用冻结铁列在 322 行中有 21 行在第 10 位小数上相差约 2e-10。提交文件采用冻结铁列（逐字节对应榜面），因此「结果可逐字节重建」成立；但「冷训练 + 重推理」路径不保证逐字节一致（该限制在 V20Y_DELIVERY_VERIFIED.json 中亦有记录：cold_prediction_byte_identical_to_original_submission=false）。"
new_risk="1. **两条推理路径的差异（已实测澄清）**：随包 joblib（不同训练环境的历史产物）推理所得铁列与提交冻结铁列有 21 行在第 10 位小数差约 2e-10；而**从官方训练数据冷训练**得到的铁列与提交铁列 **max abs diff = 0**，冷训练 + 冷推理 + 重新组装的结果与榜面提交**逐字节一致**（见 REPRODUCE.md 第 6 节与 `reproduced/REPRODUCTION_AUDIT_20261006.json`）。提交文件本身采用冻结铁列，与榜面逐字节对应。"
t=t.replace(old_risk,new_risk)
p.write_text(t,encoding="utf-8")
# 对照表修正
p2=R/"AIC-2026-53177580-提交要求对照表.md"; t2=p2.read_text(encoding="utf-8")
t2=t2.replace("| V20Y_OFFICIAL_SCORE.json |","| `04_复现说明与审计/当前最高分_证据.json`（历史版本回执见 `历史_V20Y_96.4786_OFFICIAL_SCORE.json`） |")
p2.write_text(t2,encoding="utf-8")
print("文档引用已同步")
for f in (p,p2):
    left=[l for l in f.read_text(encoding="utf-8").splitlines() if "V20Y_OFFICIAL_SCORE" in l or "V20Y_DELIVERY_VERIFIED" in l or "V20Y_RELEASE_MANIFEST" in l]
    print(f.name,"残留旧引用:",len(left))
