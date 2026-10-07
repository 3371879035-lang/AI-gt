import json, re
from pathlib import Path
T=Path(r"D:\AI+钢铁5\复赛提交文档\AIC-2026-53177580-求放过-复赛-张一涵\AIC-2026-53177580-代码工程\e235_warm_expert_train")
m=json.loads((T/"research/data/warm_experts/dev0/manifest.json").read_text(encoding="utf-8"))
print("manifest 顶层键:",list(m.keys()))
ref=m.get("refit",{})
print("refit 键:",list(ref.keys()))
e=ref["entries"][0]
print("entry 键:",list(e.keys()))
print(json.dumps({k:(str(v)[:100]) for k,v in e.items()},ensure_ascii=False,indent=1))
# 统计所有绝对路径出现次数
txt=(T/"research/data/warm_experts/dev0/manifest.json").read_text(encoding="utf-8")
abs_paths=set(re.findall(r"[A-Za-z]:\\\\\\\\[^\"\\\\]+", txt))
print("\ndev0 manifest 中绝对路径样本:")
for a in list(abs_paths)[:5]: print("  ",a[:110])
print("绝对路径出现总次数:",len(re.findall(r"[A-Za-z]:", txt)))
# 哪些文件含绝对路径
print("\n含绝对路径的随包文件:")
for p in (T/"research/data").rglob("*.json"):
    t=p.read_text(encoding="utf-8")
    n=len(re.findall(r"[A-Za-z]:\\\\", t))
    if n: print("   %-58s %d 处"%(p.relative_to(T),n))
