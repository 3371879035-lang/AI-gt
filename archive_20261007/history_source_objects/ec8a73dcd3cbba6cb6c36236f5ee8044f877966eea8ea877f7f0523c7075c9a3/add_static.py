import shutil
from pathlib import Path
W = Path(r'D:\AI+钢铁\repro_repo\work')
STAGE = Path(r'D:\AI+钢铁\repro_repo\_stage')
n=0
for rd in sorted(x for x in W.iterdir() if x.is_dir()):
    dst = STAGE/rd.name
    if not dst.exists(): continue
    for f in sorted(rd.iterdir()):
        if not f.is_file(): continue
        t = dst/f.name
        if not t.exists():
            shutil.copy2(f, t); n+=1
print('static files copied =', n)
