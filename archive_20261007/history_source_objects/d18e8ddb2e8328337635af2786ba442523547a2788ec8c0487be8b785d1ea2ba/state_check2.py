import os
from pathlib import Path
W = Path(r'C:\Users\huani\.codex\worktrees\duration-ordinal\AI+钢铁\work')
rows=[]
for d in sorted(W.iterdir()):
    if not d.is_dir(): continue
    res=0; pred=0; fold_dirs=set()
    for root,dirs,files in os.walk(d):
        base=os.path.basename(root)
        if base=='jobs':
            fold_dirs.add(os.path.relpath(os.path.dirname(root), d))
        res += sum(1 for f in files if f=='result.json')
        pred += sum(1 for f in files if f=='prediction.npz')
    if res or pred: rows.append((d.name,res,pred,len(fold_dirs)))
tot=0
for n,r,p,f in rows:
    print('%-46s result.json=%4d prediction.npz=%4d folds=%d' % (n,r,p,f)); tot+=r
print('rounds with evidence=%d  total result.json=%d' % (len(rows), tot))
