import os,sys,json,time,hashlib
from pathlib import Path
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
 os.environ[k]='1'
ROOT18=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT18/'base16'))
from setup16 import *
from model16 import Round16Regressor
from run_round15 import inner_oof
from threadpoolctl import threadpool_limits
ROOT18=Path(__file__).resolve().parent

def file_hash(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def cachefile(n,s,k):return ROOT18/f'cache/{n}_{s}_{k}.joblib'
def load_cache(n,s,k):
 c=joblib.load(cachefile(n,s,k));tr,va=fold_indices(n,s,len(Y))[k]
 assert np.array_equal(c['tr'],tr) and np.array_equal(c['va'],va) and np.array_equal(c['actual'],Y[tr]) and c['inner_seed']==20261031
 return c
