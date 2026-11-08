"""Recorded-score replay for branch allocation; not a reproduction of Dream-RSI.
Only actually observed historical outcomes can be replayed. Missing branches
are left missing, never synthesized. Predictor fitting never uses this ledger.
"""
from common8 import *
from collections import defaultdict
p6=PRE/'previous/round6_research_checkpoint/research/results/experiment_catalog.csv'
p7=PRE/'work/results/round7_search_catalog.csv'
a=pd.read_csv(p6);b=pd.read_csv(p7)
a=a.rename(columns={'candidate':'name'});a['round']=6
a['gain']=a.apply(lambda r:r.score-score(OLD[f'5fold_{int(r.seed)}_round6'])+0.0083,axis=1) if False else a.score-96.41010117321434
b['seed']=b.archive.str.extract(r'_(20261031|20261101|42)\.npz$').astype(float)
b['round']=7
b['gain']=b.apply(lambda r:r.score-score(OLD[f'5fold_{int(r.seed)}_round6']) if pd.notna(r.seed) else np.nan,axis=1)
for s,v in {20261031:96.41010117321434,42:96.40019870540672,20261101:96.4051388282958}.items():a.loc[a.seed==s,'gain']=a.loc[a.seed==s,'score']-v
rows=[]
for rnd,d in [(6,a),(7,b)]:
 for fam,g in d.groupby('family'):
  keys=g.groupby('name').agg(repeats=('seed','nunique'),mean_gain=('gain','mean'),worst_gain=('gain','min'),best_gain=('gain','max'))
  common=keys[keys.repeats==3].sort_values('mean_gain',ascending=False)
  scr=g[g.seed==20261031]
  rows.append(dict(round=rnd,family=fam,recorded_variants=len(g),screen_gain=float(scr.gain.max()),repeated_candidates=len(common),best_repeated_gain=float(common.mean_gain.iloc[0]) if len(common) else None,best_repeated_worst_gain=float(common.worst_gain.iloc[0]) if len(common) else None,repeat_candidate=str(common.index[0]) if len(common) else None))
# Replay selectors on recorded three-seed outcomes: a seed is revealed first,
# then unmodified choice is evaluated on the other two recorded seeds.
replays=[]
for rnd,d in [(6,a),(7,b)]:
 pivot=d.pivot_table(index=['family','name'],columns='seed',values='gain',aggfunc='first').dropna(subset=SEEDS)
 for seed in SEEDS:
  for penalty in [0,0.1,0.25,0.5]:
   # Search-family small-gain penalty uses only current revealed seed's scores.
   g=pivot[seed];fam_mean=g.groupby(level=0).transform('median');value=g+penalty*fam_mean
   chosen=value.idxmax();others=[s for s in SEEDS if s!=seed]
   replays.append(dict(round=rnd,revealed_seed=seed,policy_family_penalty=penalty,family=chosen[0],candidate=chosen[1],revealed_gain=float(g.loc[chosen]),recorded_other_seed_gain=float(pivot.loc[chosen,others].mean())))
report=dict(method='History-score replay plus branch pruning, inspired by Dream-RSI and RRSI; not the original agent frameworks',sources=['https://arxiv.org/abs/2609.14858','https://arxiv.org/abs/2609.24972'],limits='Partial experiment catalogs, not complete discovery trees; replay covers recorded candidates only. It evaluates search allocation, not future accuracy. The existing CV splits were used in past development.',branches=rows,replay_policies=replays,priority=['joint generator/output-link and correlated-noise fitting','structural simplification and distribution-specific curve transforms','projection pursuit residuals with training-fold branch selection'],prune_without_new_evidence=['repeating old higher-degree polynomial grids','repeating uniform residual-tree grids','more of the same 1D spectral-weight search'])
emit(report,'history_replay.json')
