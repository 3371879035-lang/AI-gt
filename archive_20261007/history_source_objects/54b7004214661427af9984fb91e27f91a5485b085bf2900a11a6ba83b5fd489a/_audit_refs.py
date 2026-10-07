import re
from pathlib import Path
N=Path(r"D:\AI+钢铁5\复赛提交文档\AIC-2026-53177580-求放过-复赛-张一涵")
code=list(N.rglob("*.py"))
targets=["iron/pipeline.joblib","pipeline.joblib","TRAIN.json","expert_keys.json","experts_full_time.npz",
         "e235_time_package_result.csv","sample_ids.json","e235_iron.txt","time_level_anchor_E235xmed18120.csv",
         "poolT","inputs/"]
print("=== 模型文件目录内各文件被代码引用情况 ===")
for t in targets:
    hits=[]
    for p in code:
        txt=p.read_text(encoding="utf-8",errors="replace")
        if t in txt: hits.append(str(p.relative_to(N)))
    print("  %-38s %s"%(t, ("引用: "+"; ".join(h[:60] for h in hits[:3])+" (%d)"%len(hits)) if hits else "★ 未被任何代码引用"))
print()
print("=== 训练子包里那份 kit 副本的大小（疑似冗余） ===")
d=N/"AIC-2026-53177580-代码工程/e235_warm_expert_train/baseline_96p513/MODEL_REPRODUCTION"
m=sum(p.stat().st_size for p in d.rglob("*") if p.is_file())
k=N/"AIC-2026-53177580-代码工程/e235_warm_expert"
mk=sum(p.stat().st_size for p in k.rglob("*") if p.is_file())
print("  baseline_96p513/MODEL_REPRODUCTION : %d 文件, %.2f MB"%(len(list(d.rglob('*'))),m/1e6))
print("  e235_warm_expert（正式推理包）      : %d 文件, %.2f MB"%(len([p for p in k.rglob('*')]),mk/1e6))
