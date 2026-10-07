"""Pre-registered seed-disjoint confirmation for the T5 structural ensemble."""
from pathlib import Path
import json, numpy as np

SRC = Path(r'D:\AI+钢铁\work\repro\overnight.py')
text = SRC.read_text(encoding='utf-8')
head = text.split('T0 = time.time()')[0]
ns = {'__name__': 'round7_seed_disjoint'}
exec(compile(head, str(SRC), 'exec'), ns)

configs = ['base', 'd3', 'w32', 'd4', 'p4']
seeds = [260935, 260936]
folds = ('dev0', 'dev1', 'dev2')
out = ns['ROOT'] / 'round7_seed_disjoint.json'
ns['say']('ROUND7 start configs=%s seeds=%s workers=%s' % (configs, seeds, ns['WORKERS']))
ok, bad = ns['ensure_pool'](configs, seeds, folds=folds)
ns['say']('ROUND7 fits ok=%d bad=%d' % (ok, bad))

base_members = [('base', s) for s in [260927, 260928, 260931, 260932, 260933, 260934]]
t5_members = base_members + [('d3', 260931), ('w32', 260931), ('d4', 260932), ('p4', 260932), ('w32', 260932), ('d3', 260932)]
rows = []
for fold in folds:
    y = ns['Y'][ns['FOLDS'][fold][1]][:, 1]
    parent = ns['pred_of'](base_members, fold)
    t5 = ns['pred_of'](t5_members, fold)
    for tag in configs:
        fresh = ns['pred_of'](base_members + [(tag, s) for s in seeds], fold)
        rows.append({
            'fold': fold,
            'candidate': f'base6_plus_{tag}_fresh2',
            'time_wmape': float(np.abs(y-fresh).sum()/np.abs(y).sum()),
            'score_delta_vs_base6': float(50*((np.abs(y-parent).sum()-np.abs(y-fresh).sum())/np.abs(y).sum())),
            'mae_delta_vs_base6': float(np.abs(y-fresh).mean()-np.abs(y-parent).mean())
        })
    rows.append({
        'fold': fold,
        'candidate': 'T5_pre_registered_members',
        'time_wmape': float(np.abs(y-t5).sum()/np.abs(y).sum()),
        'score_delta_vs_base6': float(50*((np.abs(y-parent).sum()-np.abs(y-t5).sum())/np.abs(y).sum())),
        'mae_delta_vs_base6': float(np.abs(y-t5).mean()-np.abs(y-parent).mean())
    })

out.write_text(json.dumps({'proposal': str(ns['ROOT']/'ROUND7_PROPOSAL.json'), 'rows': rows}, ensure_ascii=False, indent=2), encoding='utf-8')
for row in rows:
    ns['say']('ROUND7 %s %s score_delta=%+.9f mae_delta=%+.9f' % (row['fold'], row['candidate'], row['score_delta_vs_base6'], row['mae_delta_vs_base6']))
ns['say']('ROUND7 done; no candidate ZIP created')
