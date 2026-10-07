import hashlib, zipfile
from pathlib import Path
targets={
 "bab16175ba0dc8e921c55b65537e17e66aaf0c144f77b51f935f4cab51c0eb28":"官方96.5146票 result.csv",
 "f453e8f61db8ba2fe120579f1259178e3035106e412e0e3183161378fa030f86":"REPRO_KIT_POOL141/assemble.py 输出",
 "0208ac203b37fc23c09905620287097567e9c78e555d4c6b0eb13d61c8c4c52c":"REPRO_E235_FRESH 结果",
}
hits={k:[] for k in targets}
root=Path(r'D:\AI+钢铁1')
for p in root.rglob('*.csv'):
    try: h=hashlib.sha256(p.read_bytes()).hexdigest()
    except Exception: continue
    if h in hits: hits[h].append(str(p))
for p in root.rglob('*.zip'):
    try:
        z=zipfile.ZipFile(p)
        if 'result.csv' in z.namelist():
            h=hashlib.sha256(z.read('result.csv')).hexdigest()
            if h in hits: hits[h].append(str(p)+"  (zip内 result.csv)")
    except Exception: continue
for h,desc in targets.items():
    print("== %s  [%s]"%(desc,h[:16]))
    for f in hits[h][:12]: print("   ",f)
    print("    命中数:",len(hits[h]))
