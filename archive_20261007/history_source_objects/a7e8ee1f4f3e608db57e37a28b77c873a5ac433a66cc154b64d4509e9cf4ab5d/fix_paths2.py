from pathlib import Path
S = Path(r'D:\AI+钢铁\repro_repo\_stage')
OLD = "relative_to(REPO).as_posix()"
NEW = "relative_to(REPO).as_posix().replace('_stage/', 'work/', 1)"
n=0
for f in sorted(S.rglob('research.py')):
    t=f.read_text(encoding='utf-8')
    if OLD in t and NEW not in t:
        t2=t.replace(OLD, NEW)
        f.write_text(t2, encoding='utf-8'); n+=1; print('patched', f.relative_to(S))
print('total', n)
