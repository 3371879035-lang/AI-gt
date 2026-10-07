import zipfile, json, io, collections
import numpy as np
from pathlib import Path
G = Path(r'D:\AI+钢铁\work\repro\gh')
REPO = Path(r'D:\AI+钢铁\repro_repo')
rows=[]
for nm in ['cold-postcutoff-0_inner.zip','cold-postcutoff-2_inner.zip']:
    p = G/nm
    if not p.exists(): continue
    z = zipfile.ZipFile(p)
    cat = json.loads(z.read('work/repro_all_20260928/CATALOGUE.json').decode('utf-8'))
    byk = {t['key']: t for t in cat['tasks']}
    names = z.namelist()
    for n in names:
        if not n.endswith('result.json') or '/runs/' not in n: continue
        key = n.split('/runs/')[1].split('/')[0]
        t = byk.get(key, {})
        try:
            res = json.loads(z.read(n).decode('utf-8'))
        except Exception as e:
            rows.append((key,'result_unreadable',str(e)[:60])); continue
        pr = [x for x in names if x.startswith(n.rsplit('/',1)[0]+'/') and x.endswith('.npz')]
        new = z.read(pr[0]) if pr else None
        orig_rel = t.get('original_prediction')
        d = dict(key=key, label=t.get('label','?'), stage=(t.get('label','?').split('__')[0]), status=res.get('status'))
        try:
            with np.load(io.BytesIO(new)) as a:
                kk = 'raw' if 'raw' in a.files else a.files[0]
                newv = a[kk]
        except Exception as e:
            d['err']='npz:'+str(e)[:40]; rows.append((key,d)); continue
        if orig_rel:
            op = REPO/orig_rel
            if op.exists():
                with np.load(op) as b:
                    kk = 'raw' if 'raw' in b.files else b.files[0]
                    old = b[kk]
                if old.shape==newv.shape:
                    d['max_abs']=float(np.abs(newv-old).max()); d['mean_abs']=float(np.abs(newv-old).mean())
                    d['bit']=bool(np.array_equal(newv,old))
                else: d['shape']='%s vs %s'%(newv.shape, old.shape)
            else: d['orig']='missing_local'
        else: d['orig']='no_ref'
        rows.append((key,d))
gg=[d for k,d in rows if isinstance(d,dict) and 'max_abs' in d]
print('tasks with local original + new prediction: %d' % len(gg))
if gg:
    mx=np.array([d['max_abs'] for d in gg]); mn=np.array([d['mean_abs'] for d in gg])
    print('bit-identical (exact array equal): %d / %d' % (sum(d['bit'] for d in gg), len(gg)))
    print('max_abs  : median %.4g  p90 %.4g  max %.4g' % (np.median(mx), np.percentile(mx,90), mx.max()))
    print('mean_abs : median %.4g  p90 %.4g  max %.4g' % (np.median(mn), np.percentile(mn,90), mn.max()))
    tol=[(t, int((mx<t).sum())) for t in (1e-8,1e-6,1e-4,1e-2,0.1,1.0)]
    print('within tol:', tol)
    st=collections.defaultdict(lambda:[0,0,0.0])
    for d in gg:
        s=st[d['stage']]; s[0]+=1; s[1]+=d['bit']; s[2]=max(s[2],d['max_abs'])
    print()
    print('%-46s %5s %5s %9s' % ('stage','n','bit','max_abs'))
    for k in sorted(st): print('%-46s %5d %5d %9.4g' % (k, st[k][0], st[k][1], st[k][2]))
bad=[d for k,d in rows if isinstance(d,dict) and 'max_abs' not in d]
print(); print('unusable:', len(bad)); 
for d in bad[:8]: print('   ', d)
