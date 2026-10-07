import hashlib, os
from pathlib import Path
inv=Path(r'D:\AI+钢铁5\cloud_all\root\INVENTORY_md5.txt')
local_root=Path(r'D:\AI+钢铁5\cloud_all')
bad=[]; miss=[]; ok=0
def md5(p):
    h=hashlib.md5()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()
for line in inv.read_text(encoding='utf-8',errors='replace').splitlines():
    if not line.strip(): continue
    h,_,path=line.partition('  ')
    path=path.strip()
    rel=path.lstrip('/').replace('/','\\')
    lp=local_root/rel
    if not lp.exists(): miss.append(path); continue
    if md5(lp)==h: ok+=1
    else: bad.append((path,md5(lp),h))
print("云端清单条目: %d"%len([l for l in inv.read_text(encoding='utf-8',errors='replace').splitlines() if l.strip()]))
print("本地校验一致: %d"%ok)
print("缺失: %d   不一致: %d"%(len(miss),len(bad)))
for m in miss[:5]: print("  MISS",m)
for b in bad[:5]: print("  BAD ",b)
print("\n结论: %s"%("云端全部文件已完整落到本地，逐文件 md5 全部一致" if (not miss and not bad) else "存在差异，见上"))
