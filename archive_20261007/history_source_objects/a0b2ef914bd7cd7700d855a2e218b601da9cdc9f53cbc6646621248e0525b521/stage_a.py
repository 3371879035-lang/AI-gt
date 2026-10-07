import json, hashlib, sys
from pathlib import Path
import numpy as np

W = Path(r'C:\Users\huani\.codex\worktrees\duration-ordinal\AI+钢铁\work')
REPO = W.parent
sys.path.insert(0, str(W/'v20y_final_20260926'))
import core

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def metric(y, pred):
    y, pred = np.asarray(y,float), np.asarray(pred,float)
    w = np.abs(y-pred).sum(axis=0)/np.abs(y).sum(axis=0)
    return dict(score=float(100-50*w.sum()), wmape_iron=float(w[0]), wmape_time=float(w[1]), n=len(y))

data = core.read_train(W/'v20y_final_20260926'/'data')
Y = data[['tap_iron','tap_time_len']].to_numpy(float)

report=[]; tot=skip=0; hashbad=[]; noschema=[]
for rd in sorted([d for d in W.iterdir() if d.is_dir() and (d/'runs').is_dir()]):
    for fold in sorted((rd/'runs').iterdir()):
        if not (fold/'queue').is_dir(): continue
        pp=fold/'PROTOCOL.json'
        if not pp.exists(): continue
        p=json.loads(pp.read_text(encoding='utf-8'))
        if 'fold' not in p or 'valid' not in (p.get('fold') or {}):
            noschema.append(str(fold.relative_to(W))); continue
        for rel,dg in (p.get('inputs') or p.get('source_and_input_sha256') or {}).items():
            fp=REPO/rel
            if not fp.exists() or sha(fp)!=dg: hashbad.append(rel)
        vi=p['fold']['valid']; y=Y[vi]
        for q in sorted((fold/'queue').glob('*.json')):
            rp=fold/'jobs'/q.stem/'result.json'; pn=fold/'jobs'/q.stem/'prediction.npz'
            tot+=1
            if not (rp.exists() and pn.exists()): skip+=1; continue
            r=json.loads(rp.read_text(encoding='utf-8'))
            if r.get('status')!='completed' or 'raw_metrics' not in r: skip+=1; continue
            with np.load(pn) as z:
                key='raw' if 'raw' in z.files else ('pred' if 'pred' in z.files else None)
                if key is None: skip+=1; continue
                raw=z[key]
            if raw.shape!=y.shape: skip+=1; continue
            m=metric(y,raw); rec=r['raw_metrics']
            d=max(abs(m[k]-rec[k]) for k in ('score','wmape_iron','wmape_time'))
            report.append((rd.name,fold.name,q.stem,d,m['score']))
chk=sum(1 for r in report if r[3]<1e-9); bad=[r for r in report if r[3]>=1e-9]
print('jobs=%d  arithmetic-verified=%d  mismatched=%d  skipped=%d' % (tot,chk,len(bad),skip))
print('input-hash mismatches=%d %s' % (len(set(hashbad)), sorted(set(hashbad))[:5]))
print('protocols without fold.valid: %d %s' % (len(noschema), noschema[:8]))
bad.sort(key=lambda r:-r[3])
for r in bad[:20]: print('  %-42s %-6s %-40s maxdiff=%.3e score=%.6f' % r)
