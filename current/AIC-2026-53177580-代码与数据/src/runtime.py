from pathlib import Path
import os,sys
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
ROOT=Path(__file__).resolve().parent
BASE=ROOT/'legacy/round16_research_checkpoint'
sys.path.insert(0,str(BASE))
from setup16 import X,Y,XT,CTX,D,TEST
import joblib
def load_base():return joblib.load(BASE/'outputs/model16.joblib')
