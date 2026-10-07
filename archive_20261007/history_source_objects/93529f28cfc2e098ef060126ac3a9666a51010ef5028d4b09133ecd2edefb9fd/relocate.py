import os, re, shutil, subprocess
from pathlib import Path
NEW = Path('D:/') / ('AI+' + chr(0x94a2) + chr(0x94c1) + '1')
NEW.mkdir(exist_ok=True)
subprocess.run(['cmd','/c','subst','Z:', str(NEW)], capture_output=True)
print('root:', str(NEW).encode('unicode_escape').decode('ascii'))
Z = Path('Z:/'); SRC = Path('X:/')
if not (Z/'repro_repo').exists():
    r = subprocess.run(['robocopy', str(SRC/'repro_repo'), str(Z/'repro_repo'), '/E','/NFL','/NDL','/NJH','/NJS','/NP','/MT:8'], capture_output=True, text=True)
    print('repo copy rc=', r.returncode)
if not (Z/'T2_repro_kit').exists():
    shutil.copytree(SRC/'T2_repro_kit', Z/'T2_repro_kit')
old_pool = SRC/'research'/'overnight_20260929'/'pool'
new_pool = Z/'research'/'overnight_20260929_new'/'pool'
new_pool.mkdir(parents=True, exist_ok=True)
n = 0
if old_pool.exists():
    for f in old_pool.glob('*.npz'):
        t = new_pool/f.name
        if not t.exists():
            shutil.copy2(f, t); n += 1
print('pool new copies:', n, 'total:', len(list(new_pool.glob('*.npz'))))
src = (SRC/'work'/'repro'/'overnight.py').read_text(encoding='utf-8')
src = re.sub(r"REPO = Path\(r'[^']*'\)", "REPO = Path(r'Z:/repro_repo')", src)
src = re.sub(r"ROOT = Path\(r'[^']*'\)", "ROOT = Path(r'Z:/research/overnight_20260929_new')", src)
src = re.sub(r"KIT2 = Path\(r'[^']*'\)", "KIT2 = Path(r'Z:/T2_repro_kit')", src)
src = re.sub(r"zp = Path\(r'[^']*'\)", "zp = Path(r'Z:/')", src)
(Z/'driver').mkdir(exist_ok=True); (Z/'logs').mkdir(exist_ok=True)
out = Z/'driver'/'overnight_z.py'
out.write_text(src, encoding='utf-8')
print('driver bytes:', out.stat().st_size)
for key in ('REPO =', 'ROOT =', 'KIT2 =', 'STOP =', 'DEADLINE ='):
    print('   ', [l.strip() for l in src.splitlines() if l.startswith(key)][:1])
