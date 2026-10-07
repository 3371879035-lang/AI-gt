import json, sys
from pathlib import Path
import numpy as np
W = Path(r'C:\Users\huani\.codex\worktrees\duration-ordinal\AI+钢铁\work')
for rd in sorted([d for d in W.iterdir() if d.is_dir() and (d/'runs').is_dir()]):
    for fold in sorted((rd/'runs').iterdir()):
        if not (fold/'queue').is_dir(): continue
        pp=fold/'PROTOCOL.json'
        if not pp.exists(): continue
        p=json.loads(pp.read_text(encoding='utf-8'))
        if 'valid' not in (p.get('fold') or {}): continue
        for q in sorted((fold/'queue').glob('*.json')):
            rp=fold/'jobs'/q.stem/'result.json'; pn=fold/'jobs'/q.stem/'prediction.npz'
            why=None
            if not rp.exists(): why='no result.json'
            elif not pn.exists(): why='no prediction.npz'
            else:
                r=json.loads(rp.read_text(encoding='utf-8'))
                if r.get('status')!='completed': why='status='+str(r.get('status'))
                elif 'raw_metrics' not in r: why='no raw_metrics'
                else:
                    with np.load(pn) as z: ks=list(z.files)
                    if not ({'raw','pred'} & set(ks)): why='npz keys='+str(ks)
            if why: print('%-46s %-8s %-42s %s' % (rd.name, fold.name, q.stem, why))
