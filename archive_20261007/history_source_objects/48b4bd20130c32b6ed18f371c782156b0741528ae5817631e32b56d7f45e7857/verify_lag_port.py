import json
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
rows=[]
files=list((ROOT/'lag_port').glob('*_2024-*.json'))
assert len(files)==25,len(files)
for f in files:
    r=json.loads(f.read_text());a=np.load(f.with_suffix('.npz'))
    b=np.load(ROOT/'experiments'/f"original_rate_{r['month']}.npz")
    assert np.array_equal(a['indices'],b['indices'])
    assert np.array_equal(a['true'],b['true'])
    for mode,p in [('standalone',a['pred']),('blend50',(a['pred']+b['pred'])/2)]:
        assert p.shape==a['true'].shape and np.isfinite(p).all() and (p>0).all()
        score=max(0.,100*(1-(np.abs(a['true']-p).sum(0)/a['true'].sum(0)).mean()))
        if mode=='standalone':assert abs(score-r['score'])<1e-10
        rows.append(dict(case=r['case'],mode=mode,month=r['month'],score=score,delta=score-r['baseline']))
df=pd.DataFrame(rows);df.to_csv(ROOT/'lag_port'/'verified_scores.csv',index=False)
print(df.pivot(index=['case','mode'],columns='month',values='score').round(5).to_string())
summary=df.groupby(['case','mode']).delta.mean().rename('all5_delta').to_frame()
summary['recent3_delta']=df[df.month>='2024-09'].groupby(['case','mode']).delta.mean()
print(summary.round(6).to_string())
summary.to_csv(ROOT/'lag_port'/'mean_deltas.csv')
print('PASS: 25 saved prediction sets, IDs/truth, 25 score recomputations, and 25 fixed blends.')
