import json
from pathlib import Path
T=Path(r"D:\AI+钢铁5\复赛提交文档\AIC-2026-53177580-求放过-复赛-张一涵\AIC-2026-53177580-代码工程\e235_warm_expert_train")
print("=== 1) job JSON 中的路径字段 ===")
j=json.loads((T/"research/jobs/E235_WarmExpertSharpness__dev0.json").read_text(encoding="utf-8"))
def walk(o,pre=""):
    if isinstance(o,dict):
        for k,v in o.items(): walk(v,pre+"/"+str(k))
    elif isinstance(o,list):
        for i,v in enumerate(o[:6]): walk(v,pre+"[%d]"%i)
    elif isinstance(o,str) and len(o)>10 and ("\\" in o or ":/" in o):
        print("   %-46s = %s"%(pre,o[:120]))
walk(j)
print()
print("=== 2) training script lines touching outside paths ===")
for i,l in enumerate((T/"research/export_requested_e235.py").read_text(encoding="utf-8").splitlines(),1):
    if any(k in l for k in ("source_directory","snapshots","frozen","old/","previous","FIT.json","warm_sharpness")):
        print("   %4d: %s"%(i,l.strip()[:120]))
