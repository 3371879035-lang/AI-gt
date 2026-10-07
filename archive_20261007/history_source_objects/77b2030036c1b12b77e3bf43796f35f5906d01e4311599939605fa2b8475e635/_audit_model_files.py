import hashlib, re
from pathlib import Path
from collections import defaultdict
N=Path(r"D:\AI+钢铁5\复赛提交文档\AIC-2026-53177580-求放过-复赛-张一涵")
MF=N/"AIC-2026-53177580-模型文件"
print("=== ① 模型文件目录清单 ===")
tot=0
for p in sorted(MF.rglob("*")):
    if p.is_file():
        tot+=p.stat().st_size
        print("   %-56s %9d B"%(p.relative_to(N),p.stat().st_size))
print("   小计 %.2f MB"%(tot/1e6))
print()
print("=== ② 全包重复内容（同一哈希出现多次） ===")
h=defaultdict(list)
for p in N.rglob("*"):
    if p.is_file():
        h[hashlib.sha256(p.read_bytes()).hexdigest()].append(p.relative_to(N))
dup=[(k,v) for k,v in h.items() if len(v)>1]
dup.sort(key=lambda kv:-sum(1 for _ in kv[1]))
print("   重复组数:",len(dup))
waste=0
for k,v in dup[:12]:
    sz=(N/v[0]).stat().st_size
    extra=sz*(len(v)-1); waste+=extra
    print("   %-70s %d 份 · 单份 %d B · 冗余 %.1f KB"%(str(v[0])[:68],len(v),sz,extra/1024))
    for x in v[1:3]: print("       副本:",x)
print("   （前 12 组冗余合计 %.2f MB）"%(waste/1e6))
