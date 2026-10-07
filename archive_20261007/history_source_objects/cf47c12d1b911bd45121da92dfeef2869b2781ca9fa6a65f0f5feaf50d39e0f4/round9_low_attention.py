"""Pre-registered Round9 low-capacity pair-attention confirmation.
No old overnight driver is started; this script executes only the bounded head.
"""
from pathlib import Path
import json, numpy as np
SRC=Path(r'D:\AI+钢铁\work\repro\overnight.py')
text=SRC.read_text(encoding='utf-8')
head=text.split('T0 = time.time()')[0]
ns={'__name__':'round9_low_attention'}
exec(compile(head,str(SRC),'exec'),ns)
BASE=ns['BASE']

def attention_cfg(tag):
    r=json.loads(json.dumps(BASE))
    if tag=='attn12': r['width']=12
    elif tag=='attn20': r['width']=20
    else: raise KeyError(tag)
    r['depth']=2
    r['backbone']='additive'
    r['interaction_kind']='pair_attention'
    # P0 is inherited exactly; no new feature search in this branch.
    return r
ns['cfg']=attention_cfg
configs=['attn12','attn20']
seeds=[260939,260940]
folds=('dev0','dev1','dev2')
out=ns['ROOT']/'round9_low_attention.json'
ns['say']('ROUND9 start configs=%s seeds=%s workers=%s' % (configs,seeds,ns['WORKERS']))
ok,bad=ns['ensure_pool'](configs,seeds,folds=folds)
ns['say']('ROUND9 fits ok=%d bad=%d' % (ok,bad))
base_members=[('base',s) for s in [260927,260928,260931,260932,260933,260934]]
plans={
 'base6_plus_attn12_fresh2':base_members+[('attn12',s) for s in seeds],
 'base6_plus_attn20_fresh2':base_members+[('attn20',s) for s in seeds],
}
rows=[]
for fold in folds:
 y=ns['Y'][ns['FOLDS'][fold][1]][:,1]
 parent=ns['pred_of'](base_members,fold)
 for label,members in plans.items():
  pred=ns['pred_of'](members,fold)
  rows.append({'fold':fold,'candidate':label,'members':[list(m) for m in members],
   'time_wmape':float(np.abs(y-pred).sum()/np.abs(y).sum()),
   'score_delta_vs_base6':float(50*((np.abs(y-parent).sum()-np.abs(y-pred).sum())/np.abs(y).sum())),
   'mae_delta_vs_base6':float(np.abs(y-pred).mean()-np.abs(y-parent).mean())})
summary={}
for label in plans:
 vals=[r['score_delta_vs_base6'] for r in rows if r['candidate']==label]
 summary[label]={'all_fold_positive':bool(all(v>0 for v in vals)),'min_delta':float(min(vals)),'mean_delta':float(np.mean(vals)),'fold_deltas':vals}
out.write_text(json.dumps({'proposal':str(ns['ROOT']/'ROUND9_PROPOSAL.json'),'rows':rows,'summary':summary},ensure_ascii=False,indent=2),encoding='utf-8')
for row in rows: ns['say']('ROUND9 %s %s score_delta=%+.9f mae_delta=%+.9f'%(row['fold'],row['candidate'],row['score_delta_vs_base6'],row['mae_delta_vs_base6']))
ns['say']('ROUND9 done; no candidate ZIP created')
