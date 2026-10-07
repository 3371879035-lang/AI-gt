"""Use actual legal FIT features/labels only; no query target or outer truth."""
import importlib.util
import pickle
import sys
import numpy as np
from common import ROOT, read, write, sha

phase = ROOT/'oblivious_origin_v15'
sys.path.insert(0, str(phase))
from node_model import create, recommended_configs
from honest_model import create as forest_create
oldpath = ROOT/'local_linear_origin_v11/snapshot/honest_model.py'
oldsession = read(ROOT/'local_linear_origin_v11/SESSION.json')
if sha(oldpath) != oldsession['sources']['honest_model.py']:
    raise ValueError('Recorded actual historical source changed')
spec = importlib.util.spec_from_file_location('actual_old_routing_forest_control', oldpath)
old = importlib.util.module_from_spec(spec); sys.modules[spec.name] = old; spec.loader.exec_module(old)
if sha(oldpath) != sha(phase/'honest_model.py'):
    raise ValueError('Historical control source differs')
plans = read(phase/'DATA_MANIFEST.json')['plans']
rows = []
for fold, plan in plans.items():
    if sha(plan['inner']) != plan['inner_sha256']:
        raise ValueError('Audited data changed')
    # Only FIT arrays are accessed. Query labels are not read or copied.
    with np.load(plan['inner'], allow_pickle=False) as data:
        x, y, ids = data['fit_x'], data['fit_y'], data['fit_ids']
    if x.shape[1] != 24 or len(set(ids)) != len(ids):
        raise ValueError('Real FIT identity/schema invalid')
    cfg = dict(id='T_magnitude_time', method='honest_forest', target_scope='time', max_steps=32)
    a = forest_create(cfg); ha = a.fit(x, y, fixed=4, seed=20261002)
    b = old.create(cfg); hb = b.fit(x, y, fixed=4, seed=20261002)
    if not np.array_equal(a.predict(x), b.predict(x)) or ha['curves'] != hb['curves']:
        raise ValueError('Actual short historical control mismatch')
    direct = create(recommended_configs()[1]); hd = direct.fit(x, y, fixed=4, seed=20261002)
    altered = x.copy(); altered[:, 22:] = np.nan
    if not np.array_equal(direct.predict(x), direct.predict(altered)):
        raise ValueError('Direct read parent slots')
    twin = create(recommended_configs()[1]); twin.fit(altered, y, fixed=4, seed=20261002)
    if not np.array_equal(direct.predict(x), twin.predict(altered)):
        raise ValueError('Direct FIT read parent slots')
    residual = create(recommended_configs()[3]); hr = residual.fit(x, y, fixed=4, seed=20261002)
    if not np.array_equal(residual.predict(x)[:, 0], x[:, 22]):
        raise ValueError('Old Iron changed')
    if hd['curves'][-1]['last_epoch_gradient_norm_sums']['routing'] <= 0 or hr['curves'][-1]['last_epoch_gradient_norm_sums']['routing'] <= 0:
        raise ValueError('Actual routing gradients absent')
    for model in (direct, residual):
        if not np.array_equal(model.predict(x), pickle.loads(pickle.dumps(model)).predict(x)):
            raise ValueError('Actual save/load mismatch')
    rows.append(dict(fold=fold, data_sha256=plan['inner_sha256'], fit_rows=len(x),
                     actual_short_forest_control_exact=True, direct_NaN_parent_blind=True,
                     residual_Iron_exact=True, routing_gradients_measured=True,
                     saved_model_exact=True, query_labels_accessed=False))
write(phase/'ACTUAL_PRE_FREEZE_GATE.json', dict(passed=True, folds=rows,
      no_query_truth_or_original689=True, source_sha256=sha(phase/'node_model.py'),
      scope='actual FIT short engineering controls, not selection or competition performance'))
print(dict(passed=True, actual_FIT_folds=len(rows)))
