import shutil
from pathlib import Path
W = Path(r'D:\AI+钢铁\repro_repo\work')
STAGE = Path(r'D:\AI+钢铁\repro_repo\_stage')
n=0; dirs=0
for rd in sorted(x for x in W.iterdir() if x.is_dir()):
    dst = STAGE/rd.name
    dst.mkdir(parents=True, exist_ok=True); dirs+=1
    for f in rd.glob('*.py'):
        t = dst/f.name
        if not t.exists() or t.read_bytes()!=f.read_bytes():
            shutil.copy2(f, t); n+=1
print('sibling module dirs=%d copied=%d' % (dirs,n))
