from pathlib import Path
T=Path(r"D:\AI+钢铁5\复赛提交文档\AIC-2026-53177580-求放过-复赛-张一涵\AIC-2026-53177580-代码工程\e235_warm_expert_train")
src=(T/"research/export_requested_e235.py").read_text(encoding="utf-8")
print("=== prepare_oof 中 95-112 行原文 ===")
for i,l in enumerate(src.splitlines(),1):
    if 95<=i<=112: print("%4d|%s"%(i,l))
print()
print("=== original[...] 的所有使用 ===")
for i,l in enumerate(src.splitlines(),1):
    if "original[" in l: print("%4d|%s"%(i,l.strip()[:130]))
print()
print("=== 包内哪些文件读取 DEPLOYMENT_FREEZE / jobs 的字段 ===")
for p in list((T/"research").rglob("*.py"))+list((T/"baseline_96p513").rglob("*.py")):
    t=p.read_text(encoding="utf-8",errors="replace")
    if "DEPLOYMENT_FREEZE" in t or "curves_path" in t or "model_path'" in t:
        for i,l in enumerate(t.splitlines(),1):
            if any(k in l for k in ("DEPLOYMENT_FREEZE","curves_path","model_path")): print("  [%s] %d: %s"%(p.name,i,l.strip()[:110]))
