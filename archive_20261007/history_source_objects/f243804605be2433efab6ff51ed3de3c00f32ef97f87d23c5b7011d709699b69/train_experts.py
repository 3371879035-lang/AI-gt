"""Optional training path: refit the 6 experts of the submitted model.
NOTE (must read): training is a stochastic process; a rerun will NOT reproduce the
submitted result bit-exactly (measured drift on another machine: mean |dt| ~0.23 s,
max ~1.5 s; even on the same machine early-stop epochs vary).  The AUTHORITATIVE
reproduction path is code/assemble.py with the frozen expert outputs in model/.
Usage: python train_experts.py <seed> <out.npz> [data_dir]"""
import sys, json, importlib.util, math
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('dist', H/'distribution.py')
D = importlib.util.module_from_spec(spec); spec.loader.exec_module(D)
data_dir = Path(sys.argv[3]) if len(sys.argv) > 3 else H.parent/'data'
sys.path.insert(0, str(H))
import data_io as core
seed = int(sys.argv[1]); out = Path(sys.argv[2])
recipe = json.loads((H/'recipe.json').read_text(encoding='utf-8'))
tr = core.read_train(data_dir); te = core.read_test(data_dir)
x = tr[core.ALL_FEATURES].to_numpy(float); y = tr[['tap_iron','tap_time_len']].to_numpy(float)
xe = te[core.ALL_FEATURES].to_numpy(float)
pred, meta = D.fit_predict(recipe, x, y, xe, seed=seed, feature_names=core.ALL_FEATURES)
np.savez_compressed(out, pred=pred, selected_epochs=np.array(meta['selected_epochs']))
print('seed', seed, 'selected_epochs', meta['selected_epochs'], '->', out)
