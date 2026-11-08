import os,sys
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'round11_exploration'))
from common11 import X,Y,SEEDS,FEATURES,OLD,folds,score,report
sys.path.insert(0,str(ROOT.parent/'round9_research_checkpoint/round9'))
from round9_model import Round9Regressor
from round6_shapes import Shape6,ScalePriorShape
from pure_model import TIME,IRON
import numpy as np,pandas as pd,json,time,joblib
from threadpoolctl import threadpool_limits
(ROOT/'results').mkdir(exist_ok=True)
