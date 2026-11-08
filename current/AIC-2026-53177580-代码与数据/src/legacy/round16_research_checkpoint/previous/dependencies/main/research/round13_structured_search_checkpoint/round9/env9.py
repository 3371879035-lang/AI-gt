"""Import the unchanged round-eight predictor; no datasets are loaded here."""
import os
for _k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ[_k] = '1'
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent / 'round8' / 'round8_research_checkpoint'
sys.path.insert(0, str(BASE / 'round8'))
from round8_model import Round8Regressor, FEATURES
DATA = BASE / 'round7_research_checkpoint' / 'previous' / 'round6_research_checkpoint' / 'round5_research_checkpoint' / 'data'
SEEDS = [20261031, 42, 20261101]

