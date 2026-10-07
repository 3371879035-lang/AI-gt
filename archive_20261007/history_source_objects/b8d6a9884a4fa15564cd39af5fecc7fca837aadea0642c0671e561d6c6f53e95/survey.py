import json
from pathlib import Path
W = Path(r'C:\Users\huani\.codex\worktrees\duration-ordinal\AI+钢铁\work')
rows = []
for rd in sorted(W.iterdir()):
    if not rd.is_dir(): continue
    runs = rd/'runs'
    qdirs = []
    if runs.is_dir():
        for sub in sorted(runs.iterdir()):
            if (sub/'queue').is_dir(): qdirs.append(sub)
    if not qdirs: continue
    tot=0; done=0
    for sub in qdirs:
        qs=list((sub/'queue').glob('*.json')); tot+=len(qs)
        done+=sum(1 for q in qs if (sub/'jobs'/q.stem/'result.json').exists())
    rows.append((rd.name, len(qdirs), tot, done))
print('%-52s %5s %6s %6s' % ('round','folds','jobs','done'))
tot=0; done=0
for n,f,t,d in rows:
    print('%-52s %5d %6d %6d' % (n,f,t,d)); tot+=t; done+=d
print('TOTAL jobs=%d done=%d' % (tot,done))
