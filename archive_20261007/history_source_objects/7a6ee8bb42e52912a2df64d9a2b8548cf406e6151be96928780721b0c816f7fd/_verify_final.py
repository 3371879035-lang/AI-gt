import hashlib
from pathlib import Path
inv=Path(r'D:\AI+钢铁5\CHECK_md5_final.txt'); root=Path(r'D:\AI+钢铁5\cloud_all')
def md5(p):
    h=hashlib.md5()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()
n=ok=0; miss=[]; bad=[]
for line in inv.read_text(encoding='utf-8',errors='replace').splitlines():
    if not line.strip(): continue
    n+=1
    h,_,p=line.partition('  '); p=p.strip()
    lp=root/Path(p.lstrip('/').replace('/','\\'))
    if not lp.exists(): miss.append(p); continue
    if md5(lp)==h: ok+=1
    else: bad.append(p)
print("云端最终清单条目 : %d"%n)
print("本地完全一致     : %d"%ok)
print("缺失             : %d"%len(miss))
print("md5 不一致       : %d"%len(bad))
for m in miss[:8]: print("   MISS",m)
for b in bad[:8]:  print("   BAD ",b)
