import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
import numpy as np,pandas as pd,json,time,joblib
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parent
_d=np.load(ROOT/'data/train.npz');FEATURES=_d['feature_names'].tolist();X=pd.DataFrame(_d['X'],columns=FEATURES);Y=_d['Y'];SEEDS=[20261031,42,20261101]
OLD=dict(np.load(ROOT/'data/reference_oof.npz'))
def folds(seed=20261031,n=5):return list(KFold(n,shuffle=True,random_state=seed).split(X))
def score(p,y=Y):return float(100-50*(np.abs(p-y).sum(0)/y.sum(0)).sum())
def report(p,y=Y):
 e=np.abs(p-y);w=e.sum(0)/y.sum(0)
 return {'score':float(100-50*w.sum()),'iron_wmape':float(w[0]),'time_wmape':float(w[1]),'iron_mae':float(e[:,0].mean()),'time_mae':float(e[:,1].mean())}
