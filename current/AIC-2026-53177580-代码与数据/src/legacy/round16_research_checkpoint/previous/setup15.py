import os,sys,time,json
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[key]='1'
from pathlib import Path
import numpy as np,pandas as pd,joblib
ROOT=Path(__file__).resolve().parent
MAIN=(ROOT/'dependencies/main') if (ROOT/'dependencies/main').exists() else Path('/mnt/data/r14main/round14_research_checkpoint')
ALT=(ROOT/'dependencies/alt') if (ROOT/'dependencies/alt').exists() else Path('/mnt/data/r14alt/round14_research')
sys.path.insert(0,str(MAIN/'round14'))
from common14 import FEATURES,load_data,metrics,fold_indices,Round8Regressor,LatentOnlyRegressor,MixedGeneratorCorrection,SOURCE
sys.path.insert(0,str(MAIN/'round14/joint/centers'))
from center_model import TimeCenterCorrection
D=load_data();TEST=load_data('test');X=D[FEATURES];Y=D[['tap_iron','tap_time_len']].to_numpy();XT=TEST[FEATURES]
CTX=pd.concat([X,XT],ignore_index=True)
SEEDS=[20261031,42,20261101]
for p in ['cache','results','models']: (ROOT/p).mkdir(exist_ok=True)
P14=dict(np.load(MAIN/'round14/final/combined_oof.npz',allow_pickle=True))
PALT=dict(np.load(ALT/'experiment14/round14_oof.npz',allow_pickle=True))
