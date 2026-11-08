import os,sys
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
ROOT=Path(__file__).resolve().parent
for directory in ['cache','models','results']:(ROOT/directory).mkdir(exist_ok=True)
PRE=ROOT.parent/'round7_research_checkpoint'
sys.path.insert(0,str(PRE/'work'))
from common7 import X,Y,D,T,FEATURES,SEEDS,folds,metrics
from round7_model import Round7Regressor
import numpy as np,pandas as pd,joblib,json,time
from threadpoolctl import threadpool_limits
from joblib import Parallel,delayed
OLD=dict(np.load(PRE/'work/results/round7_final_oof.npz'))
def score(p,y=Y):return float(100-50*(abs(p-y).sum(0)/y.sum(0)).sum())
def emit(o,filename=None):
 print(json.dumps(o,ensure_ascii=False),flush=True)
 if filename: (ROOT/'results'/filename).write_text(json.dumps(o,ensure_ascii=False,indent=2))
def cache(n,s,k):return joblib.load(ROOT/'cache'/f'{n}_{s}_{k}.joblib')
