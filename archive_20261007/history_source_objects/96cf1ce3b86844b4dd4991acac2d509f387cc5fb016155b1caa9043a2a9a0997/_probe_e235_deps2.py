import json
from pathlib import Path
T=Path(r"D:\AI+钢铁5\复赛提交文档\AIC-2026-53177580-求放过-复赛-张一涵\AIC-2026-53177580-代码工程\e235_warm_expert_train")
j=json.loads((T/"research/jobs/E235_WarmExpertSharpness__dev0.json").read_text(encoding="utf-8"))
print("source_files:",json.dumps(j["source_files"],ensure_ascii=False,indent=1))
print("source_hash:",j.get("source_hash"))
snap=Path(j["source_directory"])
print("\n外部快照目录:",snap,"存在:",snap.is_dir())
if snap.is_dir():
    tot=0
    for p in sorted(snap.rglob("*")):
        if p.is_file():
            tot+=p.stat().st_size
            print("   %-46s %9d B"%(p.relative_to(snap),p.stat().st_size))
    print("   合计 %.2f MB"%(tot/1e6))
cf=T/"20261001_until20/cache/canonical_data/canonical_fits"
d=list(cf.glob("*"))[0]
print("\n已随包的 canonical fit:",d.name)
print("   含 models/: ",(d/"models").is_dir(),"| models 文件数:",len(list((d/"models").rglob("*"))) if (d/"models").is_dir() else 0)
print("   models/ARTIFACT_MANIFEST.json:",(d/"models/ARTIFACT_MANIFEST.json").exists())
fm=json.loads((d/"FIT.json").read_text(encoding="utf-8"))
print("   FIT.json 里的 identity 前缀:",fm["identity"][:24],"| models_manifest_sha256 存在:",bool(fm.get("models_manifest_sha256")))
