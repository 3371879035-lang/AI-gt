from pathlib import Path
p = Path(r"D:\AI+钢铁5\复赛提交文档\AIC-2026-53177580-求放过-复赛-张一涵\AIC-2026-53177580-README.md")
t = p.read_text(encoding="utf-8")
old = "## 复现口径说明（一句话）"
if old in t:
    i = t.index(old)
    # 找到该段标题前的空行位置，整块替换为一句
    head = t[:i].rstrip() + "\n"
    new = "\n本材料用随包代码与权重（或从零重训出的组件）能在离线环境重建出与提交完全相同的 `result.csv`（逐字节一致），材料中出现的 96.5146 / WMAPE 数值均为排行榜回执的转录。\n"
    p.write_text(head + new, encoding="utf-8")
    print("已替换为单句口径说明")
else:
    print("未找到原段落，当前末尾：")
    print(t[-400:])
print("---- 新末尾 ----")
print(p.read_text(encoding="utf-8")[-260:])