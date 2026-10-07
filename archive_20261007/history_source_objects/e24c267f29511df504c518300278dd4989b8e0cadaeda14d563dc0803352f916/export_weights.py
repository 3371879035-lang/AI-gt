"""Export serialized expert weights for T2, using the FROZEN model code path.
Captures the trained nn.Module from the closure of _stage's infer() and verifies
that weight-based inference reproduces the frozen per-seed predictions exactly."""
import os, sys, json, hashlib, importlib.util, math
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from concurrent.futures import ThreadPoolExecutor
KIT = Path(r'D:\AI+钢铁\T2_repro_kit')
REPO = Path(r'D:\AI+钢铁\repro_repo')
DIST = KIT/'code'/'distribution.py'
OUTD = KIT/'model'/'weights'; OUTD.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(REPO/'work'/'v20y_final_20260926'))
import core
def load(name, path):
    spec=importlib.util.spec_from_file_location(name,path); m=importlib.util.module_from_spec(spec)
    sys.modules[name]=m; spec.loader.exec_module(m); return m
D = load('frozen_distribution', DIST)
recipe = json.loads((KIT/'code'/'recipe.json').read_text(encoding='utf-8'))
p = D.validate_recipe(recipe)
data = core.read_train(REPO/'work'/'v20y_final_20260926'/'data')
test = core.read_test(REPO/'work'/'v20y_final_20260926'/'data')
X = data[core.ALL_FEATURES].to_numpy(float); Y = data[['tap_iron','tap_time_len']].to_numpy(float)
XE = test[core.ALL_FEATURES].to_numpy(float)
ids=[list(core.ALL_FEATURES).index(n) for n in p['input_features']]
x, xe = X[:,ids], XE[:,ids]
cols=[1]
def grab(infer, name):
    for n, c in zip(infer.__code__.co_freevars, infer.__closure__ or ()):
        if n == name: return c.cell_contents
    raise KeyError(name + ' not in ' + str(infer.__code__.co_freevars))
def export(seed):
    f = OUTD/f'expert_{seed}.pt'
    import torch
    torch.set_num_threads(1)
    order = np.random.default_rng(seed).permutation(len(x))
    n_stop = max(1, int(math.ceil(len(x)*p['inner_fraction'])))
    stop_ids, train_ids = order[:n_stop], order[n_stop:]
    with threadpool_limits(limits=1):
        infer1, inner = D._stage(x[train_ids], Y[train_ids], cols, p, seed, stop_x=x[stop_ids], stop_y=Y[stop_ids])
        infer2, final = D._stage(x, Y, cols, p, seed, epochs=inner['selected_epochs'])
    model = grab(infer2, 'model')
    pred = infer2(xe)
    with np.load(KIT/'experts'/f'pred_{seed}.npz') as z: frozen = z['pred']
    ok = np.array_equal(pred, frozen)
    torch.save({'state_dict': model.state_dict(), 'recipe': recipe, 'seed': seed,
                'cols': cols, 'selected_epochs': int(inner['selected_epochs']),
                'frozen_prediction_sha256': hashlib.sha256((KIT/'experts'/f'pred_{seed}.npz').read_bytes()).hexdigest()}, f)
    print('seed %d epochs %d  weights=%s  pred==frozen: %s' % (seed, inner['selected_epochs'], f.name, ok), flush=True)
    return seed, ok
with ThreadPoolExecutor(max_workers=1) as ex:
    res = list(ex.map(export, [260927,260928,260931,260932,260933,260934]))
print('ALL BIT-EXACT:', all(ok for _,ok in res))


