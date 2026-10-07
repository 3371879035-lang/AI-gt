import shutil, traceback
from pathlib import Path
W = Path(r'C:\Users\huani\.codex\worktrees\duration-ordinal\AI+钢铁\work')
SCRATCH = W.parent/'_repro'
rounds = [d for d in sorted(W.iterdir()) if d.is_dir() and any((d/'runs').glob('*/queue'))]
for rd in rounds:
    for f in sorted(rd.glob('*.py')):
        dst = SCRATCH/rd.name/f.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            shutil.copy2(f, dst)
        except Exception as e:
            print('FAIL', rd.name, f.name, type(e).__name__, e)
