import json
from pathlib import Path
N=Path(r"D:\AI+钢铁5\复赛提交文档\AIC-2026-53177580-求放过-复赛-张一涵")
E=N/"AIC-2026-53177580-代码工程/e235_warm_expert"
m=json.loads((E/"E235_ARTIFACT_MANIFEST.json").read_text(encoding="utf-8"))
listed=set(k.replace("\\","/") for k in m)
files=[p for p in E.rglob("*") if p.is_file()]
notlisted=[p for p in files if str(p.relative_to(E)).replace("\\","/") not in listed]
print("清单条目 %d | 实际文件 %d | 未列入清单 %d"%(len(listed),len(files),len(notlisted)))
print("\n未列入清单的文件：")
for p in sorted(notlisted):
    print("   %-52s %8d B"%(str(p.relative_to(E)),p.stat().st_size))
print("\n清单中但缺失的文件：")
for k in sorted(listed):
    if not (E/k).exists(): print("   缺失:",k)
