"""Shared round-ten environment and unchanged data/score definitions."""
import os
for _name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '1'
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent/'round9'))
from env9 import BASE, FEATURES, SEEDS, Round8Regressor
from data9 import load_data, metrics, fold_indices
for _folder in ('cache','results','models'):
    (ROOT/_folder).mkdir(exist_ok=True)

