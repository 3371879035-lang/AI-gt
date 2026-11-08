"""Round17 data/paths; labels confined to explicit training arguments."""
import os,sys,time,json,hashlib
from pathlib import Path
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
ROOT17=Path(__file__).resolve().parent
R16=ROOT17/'previous' if (ROOT17/'previous').exists() else Path('/mnt/data/r16/round16_research_checkpoint')
sys.path.insert(0,str(R16))
from setup16 import *
from model16 import Round16Regressor
from run_round15 import inner_oof
from threadpoolctl import threadpool_limits
ROOT17=Path(__file__).resolve().parent
for name in ['cache','results','logs','outputs','validation']:(ROOT17/name).mkdir(exist_ok=True)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def pooled_score(p):return metrics(Y,p)['score']
