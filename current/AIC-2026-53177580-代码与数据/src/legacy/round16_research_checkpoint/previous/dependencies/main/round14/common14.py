"""Shared paths and read-only definitions for the resumed research cycle."""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parent
SOURCE = WORKSPACE / 'research/round13_structured_search_checkpoint'
sys.path.insert(0, str(SOURCE / 'round10'))
sys.path.insert(0, str(SOURCE / 'round13/generator'))
from env10 import FEATURES, load_data, metrics, fold_indices, Round8Regressor
from candidate10 import LatentOnlyRegressor
from mixed_generator_model import MixedGeneratorCorrection
CACHE = SOURCE / 'round10/cache'
SEEDS = [20261031, 42, 20261101]
