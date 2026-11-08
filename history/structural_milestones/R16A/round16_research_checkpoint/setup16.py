import os,sys
from pathlib import Path
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
HERE=Path(__file__).resolve().parent
R15ROOT=(HERE/'previous') if (HERE/'previous').exists() else Path('/mnt/data/work16/round15_research_checkpoint')
sys.path.insert(0,str(R15ROOT))
from setup15 import *
from model15 import Round15Regressor
ROOT16=HERE
P15=dict(np.load(R15ROOT/'results/validation_20261031_42_20261101.npz',allow_pickle=True))
for name in ['cache','results','outputs','validation']:(ROOT16/name).mkdir(exist_ok=True)
