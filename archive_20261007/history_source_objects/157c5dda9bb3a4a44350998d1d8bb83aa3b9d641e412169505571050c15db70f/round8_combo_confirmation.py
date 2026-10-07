"""Pre-registered Round8 confirmation of d3/p4 fresh structures and their fixed interaction."""
from pathlib import Path
import json, numpy as np

SRC = Path(r'D:\AI+钢铁\work\repro\overnight.py')
text = SRC.read_text(encoding='utf-8')
head = text.split('T0 = time.time()')[0]
ns = {'__name__': 'round8_combo_confirmation'}
exec(compile(head, str(SRC), 'exec'), ns)

configs = ['base', 'd3', 'p4']
seeds = [260937, 260938]
folds = ('dev0', 'dev1', 'dev2')
out = ns['ROOT'] / 'round8_combo_confirmation.json'
ns['say']('ROUND8 start configs=%s seeds=%s workers=%s' % (configs, seeds, ns['WORKERS']))
ok, bad = ns['ensure_pool'](configs, seeds, folds=folds)
ns['say']('ROUND8 fits ok=%d bad=%d' % (ok, bad))

base_members = [('base', s) for s in [260927, 260928, 260931, 260932, 260933, 260934]]
T5_members = base_members + [('d3', 260931), ('w32', 260931), ('d4', 260932), ('p4', 260932), ('w32', 260932), ('d3', 260932)]
# Every combination is fixed before reading Round8 scores.
plans = {
    'base6_plus_d3_fresh2': base_members + [('d3', s) for s in seeds],
    'base6_plus_p4_fresh2': base_members + [('p4', s) for s in seeds],
    'base6_plus_d3_p4_fresh2': base_members + [('d3', s) for s in seeds] + [('p4', s) for s in seeds],
    'T5_pre_registered_members_context': T5_members,
}
rows = []
for fold in folds:
    y = ns['Y'][ns['FOLDS'][fold][1]][:, 1]
    parent = ns['pred_of'](base_members, fold)
    for label, members in plans.items():
        pred = ns['pred_of'](members, fold)
        rows.append({
            'fold': fold,
            'candidate': label,
            'members': [list(m) for m in members],
            'time_wmape': float(np.abs(y-pred).sum()/np.abs(y).sum()),
            'score_delta_vs_base6': float(50*((np.abs(y-parent).sum()-np.abs(y-pred).sum())/np.abs(y).sum())),
            'mae_delta_vs_base6': float(np.abs(y-pred).mean()-np.abs(y-parent).mean()),
        })
out.write_text(json.dumps({'proposal': str(ns['ROOT']/'ROUND8_PROPOSAL.json'), 'rows': rows}, ensure_ascii=False, indent=2), encoding='utf-8')
for row in rows:
    ns['say']('ROUND8 %s %s score_delta=%+.9f mae_delta=%+.9f' % (row['fold'], row['candidate'], row['score_delta_vs_base6'], row['mae_delta_vs_base6']))
ns['say']('ROUND8 done; no candidate ZIP created')
