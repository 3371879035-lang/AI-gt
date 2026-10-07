from pathlib import Path
# 修正两条 kernel 线的 gate：加入 |level|<0.01s 并把 level 写进 ledger 记录
for name in ("iron_line.py", "time_kernel_line.py"):
    p = Path(r"Z:\driver")/name; t = p.read_text(encoding="utf-8")
    if 'rec["gate"] = bool(rec["sel_neg"] >= 8 and rec["conf_neg"] == 5)' in t:
        t = t.replace('rec["gate"] = bool(rec["sel_neg"] >= 8 and rec["conf_neg"] == 5)',
                      'rec["level"] = float(level)\n    rec["gate"] = bool(rec["sel_neg"] >= 8 and rec["conf_neg"] == 5 and abs(float(level)) < 0.01 and rec.get("baseline") == "v20y_pipeline")')
    p.write_text(t, encoding="utf-8"); print(name, "gate patched:", 'abs(float(level)) < 0.01' in t)
