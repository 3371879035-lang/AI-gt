"""Select on September/October only; never reads November predictions."""
import argparse,csv,json
from pathlib import Path
import numpy as np
from core import metrics
from models import CONFIGS

def select(cache, output_config="selection.json"):
    root=Path(cache); y=np.load(root/'features.npz')['y']; months=['2024-09','2024-10']
    P={}; ids={}
    for m in months:
        ids[m]=np.load(root/'dev'/f'{m}_ids.npy')
        P[m]={}
        for directory in ['dev','dev_extra']:
            p=np.load(root/directory/f'{m}_predictions.npz')
            P[m].update({k:p[k] for k in p.files})
    mean_scores={k:float(np.mean([metrics(y[ids[m]],P[m][k])['score'] for m in months])) for k in P[months[0]] if k!='naive'}
    ranking=sorted(mean_scores,key=lambda x:mean_scores[x],reverse=True)
    candidates=[]
    for k in [1,2,3]:
        names=ranking[:k]
        for alpha in [0.,.25,.5,.75]:
            weights={name:(1-alpha)/k for name in names}
            if alpha: weights['naive']=alpha
            scores=[]
            for month in months:
                p=sum(P[month][name]*w for name,w in weights.items())
                scores.append(metrics(y[ids[month]],p)['score'])
            candidates.append(dict(weights=weights,mean_score=float(np.mean(scores)),monthly_scores=scores))
    best=max(candidates,key=lambda x:x['mean_score'])
    cfg={'selected_on':months,'outer_holdout':'2024-11','seed':42,
         'selection_rule':'rank models by mean two-month score; equal-weight top 1/2/3 with naive shrinkage 0/25/50/75%; select highest mean score',
         'weights':best['weights'],'model_configs':{k:CONFIGS[k] for k in best['weights'] if k!='naive'},
         'dev_mean_score':best['mean_score'],'dev_monthly_scores':best['monthly_scores'],
         'single_model_ranking':mean_scores,'hourly_delay_hours':1,'history_policy':'frozen_at_calendar_month_start'}
    Path(output_config).write_text(json.dumps(cfg,indent=2),encoding='utf-8')
    (root/'ensemble_candidates.json').write_text(json.dumps(candidates,indent=2),encoding='utf-8')
    print(json.dumps(cfg,indent=2))
    rows=[]
    for m in months:
        p=sum(P[m][name]*w for name,w in cfg['weights'].items());np.save(root/f'dev_selected_{m}.npy',p)
        rows.append(dict(month=m,split='development',**metrics(y[ids[m]],p)))
    with (root/'selected_dev_metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    return cfg
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--cache',default='../work');p.add_argument('--output-config',default='selection.json');a=p.parse_args();select(a.cache,a.output_config)
