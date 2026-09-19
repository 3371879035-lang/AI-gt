"""Independent saved-prediction score checks and mixture-median edge checks."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from run_duration_regimes import mixture_median
ROOT=Path(__file__).resolve().parent
values=np.array([80.,90.,110.,120.,150.,180.])
labels=np.array([0,0,1,1,2,2])
prob=np.array([[1,0,0],[0,1,0],[0,0,1],[.2,.3,.5]])
actual=mixture_median(values,labels,prob)
assert np.array_equal(actual,[80,110,150,120]),actual
rows=[]
for file in sorted((ROOT/'duration_regimes').glob('*_2024-*.json')):
    r=json.loads(file.read_text()); a=np.load(file.with_suffix('.npz'))
    assert len(a['indices'])==len(set(a['indices']))==r['n_valid']
    assert np.allclose(a['prob'].sum(axis=1),1) and (a['prob']>=0).all()
    for name,m in r['results'].items():
        y=a['true']; p=a[name]
        assert p.shape==y.shape and np.isfinite(p).all() and (p>0).all()
        score=max(0,100*(1-np.mean(np.abs(y-p).sum(axis=0)/y.sum(axis=0))))
        assert abs(score-m['score'])<1e-10
        rows.append(dict(group=r['group'],month=r['month'],method=name,score=score,
                         delta=score-r['baseline']['score']))
assert len(rows)==30,len(rows)
df=pd.DataFrame(rows);df.to_csv(ROOT/'duration_regimes'/'scores.csv',index=False)
print(df.pivot(index=['group','method'],columns='month',values='score').round(5).to_string())
print('Mean score deltas:')
print(df.groupby(['group','method']).delta.mean().to_string())
print('PASS: 30 saved score checks; 10 probability/ID checks; mixture median edge cases.')
