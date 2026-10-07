"""Round36: low-capacity sensor-group cross Time-only interaction.

This is a new structural child: explicit sensor-group cross contexts (pressure/thermal/burden/operation), not pair_attention, bivariate, product_augmented, sparse_lowrank, or residual_gate. It fits only the development outer-train rows and evaluates
only the held-out development rows. The frozen T2 parent and Iron are unchanged.
No test labels, platform score, RL, or ZIP export is used.
"""
from pathlib import Path
import importlib.util, json, hashlib, numpy as np
from threadpoolctl import threadpool_limits
ROOT=Path(r'D:\AI+钢铁\research\overnight_20260929')
MOD=ROOT/'distribution_group_cross.py'
COMMON=Path(r'D:\AI+钢铁\work\repro\overnight.py')
NS={"__name__":"round36_common"}
# Load only common definitions; avoid its overnight search loop.
exec(compile(COMMON.read_text(encoding='utf-8').split('T0 = time.time()')[0], str(COMMON), 'exec'), NS)
load=NS['load']; FOLDS=NS['FOLDS']; X=NS['X']; Y=NS['Y']; NAMES=NS['NAMES']; MDV2=NS['MDV2']; PARENT=NS['PARENT']; pred_of=NS['pred_of']; cached_time=NS['cached_time']
mod=load('distribution_group_cross_r36', MOD)
BASE=NS['BASE']
RECIPE=json.loads(json.dumps(BASE)); RECIPE.update({
    'target_scope':'time','width':12,'depth':2,'backbone':'additive',
    'pair_names':json.loads(json.dumps(BASE['pair_names'])),
    'interaction_kind':'group_cross','min_epochs':80,'epochs':300,
    'patience':40,'eval_every':5,
})
SEEDS=[260975,260976]; TAG='group_cross'
OUT=ROOT/'round36_group_cross.json'; LOG=ROOT/'round36_group_cross.log'; CACHE=ROOT/'pool'

def say(s):
    print(s,flush=True); LOG.open('a',encoding='utf-8').write(s+'\n')

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def fit_one(seed,fold):
    tr,va=FOLDS[fold]
    with threadpool_limits(limits=1):
        pred,meta=mod.fit_predict(RECIPE,X[tr],Y[tr],X[va],seed=seed,feature_names=NAMES)
    path=CACHE/f'{TAG}__{seed}__{fold}.npz'; np.savez_compressed(path,time=pred[:,1],epochs=np.array(meta['selected_epochs']))
    return {'fold':fold,'seed':seed,'path':str(path),'selected_epochs':int(meta['selected_epochs']),'trainable_parameters':int(meta.get('trainable_parameters',-1)),'sha256':sha(path)}

def get_time(seed,fold):
    path=CACHE/f'{TAG}__{seed}__{fold}.npz'
    if not path.exists(): return fit_one(seed,fold)['path']
    return str(path)

say('ROUND36 start: sensor-group cross Time-only, compare local exact held-out dev folds vs frozen T2 parent; no test labels')
rows=[]
for seed in SEEDS:
    for fold in ('dev0','dev1','dev2'):
        rows.append(fit_one(seed,fold)); say('fit '+json.dumps(rows[-1],ensure_ascii=False))

def candidate(seed,fold):
    y=Y[FOLDS[fold][1],1]
    parent=pred_of(PARENT,fold)
    with np.load(CACHE/f'{TAG}__{seed}__{fold}.npz') as z: q=z['time']
    members=PARENT+[(TAG,seed)]
    # exact deployed formula: MDV2 0.5 + equal mean of six parent experts + child
    pred=0.5*MDV2[fold]+0.5*np.mean([cached_time(t,s,fold) for t,s in members[:-1]]+[q],axis=0)
    old=np.abs(y-parent).mean(); new=np.abs(y-pred).mean()
    den=np.abs(y).sum(); oldw=np.abs(y-parent).sum()/den; neww=np.abs(y-pred).sum()/den
    return {'fold':fold,'seed':seed,'parent_time_wmape':float(oldw),'candidate_time_wmape':float(neww),'mae_delta_seconds':float(new-old),'score_delta_time':float(50*(oldw-neww)),'score_delta_total':float(50*(oldw-neww)),'finite':bool(np.isfinite(pred).all()),'positive':bool((pred>0).all()),'n':len(y)}
summary={}
for seed in SEEDS:
    rr=[candidate(seed,f) for f in ('dev0','dev1','dev2')]; ds=[r['score_delta_total'] for r in rr]
    summary[str(seed)]={'folds':rr,'mean_score_delta_total':float(np.mean(ds)),'worst_fold':float(np.min(ds)),'all_fold_positive':bool(all(x>0 for x in ds)),'valid':bool(all(r['finite'] and r['positive'] for r in rr))}
    say('seed '+str(seed)+' deltas '+json.dumps(ds))
res={'round':'36','family':'low_capacity_attention','mechanism':'sensor_group_cross_gated_context','recipe':RECIPE,'seeds':SEEDS,'parent':'T2_6seed_ProductTime','parent_formula':'0.5*MDV2 + 0.5*mean(6 frozen T2 Time experts)','comparison':'LOCAL ONLY: exact held-out development fold WMAPE/score deltas versus frozen T2 parent; no platform score','rows':rows,'summary':summary,'no_test_labels_for_fitting':True,'no_rl':True,'iron_policy':'unchanged/inherited','no_zip':True,'no_upload':True}
OUT.write_text(json.dumps(res,ensure_ascii=False,indent=2),encoding='utf-8'); say('ROUND36 done; no promotion or candidate ZIP')


