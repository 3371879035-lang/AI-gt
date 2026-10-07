import re, shutil
from pathlib import Path
S = Path(r'D:\AI+钢铁\repro_repo\_stage')
pat = re.compile(r"relative_to\(HERE\.parents\[1\]\)")
hits=0
for f in sorted(S.rglob('*.py')):
    t = f.read_text(encoding='utf-8', errors='replace')
    if pat.search(t):
        # normalise staged path back to repo-relative 'work/...' key
        t2 = t.replace("relative_to(HERE.parents[1])", "relative_to(HERE.parents[1]) if not str(SOURCE).startswith(str(HERE.parents[1]/'_stage')) else Path('work')/SOURCE.relative_to(HERE.parents[1]/'_stage')")
        if t2 != t:
            f.write_text(t2, encoding='utf-8'); hits+=1; print('patched', f.relative_to(S))
        else:
            print('seen-not-replaced', f.relative_to(S))
print('files patched =', hits)
