"""Offline residual localization. Does not export parameters or train a model."""
import runtime
from runtime import X, XT, TEST
from rebuilt_modules import CORE
from pathlib import Path
import numpy as np
import pandas as pd
import joblib, json

root = Path('D:/AI钢铁/C17_rebuild/identified_seed170104_20261102')
out = root/'residual_localization'
out.mkdir()
reference = pd.read_csv(runtime.ROOT/'reference_c17.csv').iloc[:, 1:].to_numpy()
records = {}
for name in ['full_model', 'formula_output_refit']:
    model = joblib.load(root/name/'model.joblib')
    pred = model.predict(XT)
    delta = pred-reference
    z = model.cubic.scaler.transform(model.cubic.raw(XT))
    boundary = np.any(abs(z) >= 3, axis=1)
    core = model.curvature.input_scale.transform(XT[CORE])
    core_boundary = np.any(abs(core) >= 4, axis=1)
    def stats(mask):
        return dict(rows=int(mask.sum()), mean_iron=float(abs(delta[mask,0]).mean()),
                    mean_time_seconds=float(abs(delta[mask,1]).mean()*60),
                    max_time_seconds=float(abs(delta[mask,1]).max()*60))
    row = dict(cubic_clipped=stats(boundary), cubic_unclipped=stats(~boundary),
               curvature_clipped=stats(core_boundary), curvature_unclipped=stats(~core_boundary))
    # Diagnose whether the remaining function lies in the tangent of the
    # already identified three directions. This fit is never used by training.
    train_z = model.cubic.coordinates(X)
    test_z = model.cubic.coordinates(XT)
    train_low = np.c_[np.ones(len(X)), train_z]
    test_low = np.c_[np.ones(len(XT)), test_z]
    alpha = model.cubic.projection_alpha
    inv = np.linalg.solve(train_low.T@train_low+alpha*np.eye(train_low.shape[1]), train_low.T)
    tangent = []
    for u, projection, scale in model.cubic.components:
        jac_train = 3*(train_z@u)[:,None]**2*train_z
        jac_test = 3*(test_z@u)[:,None]**2*test_z
        tangent.append((jac_test-test_low@(inv@jac_train))/scale)
    tangent = np.column_stack(tangent+[model.cubic.design(XT)])
    error = -2*np.log(reference[:,1]/pred[:,1])
    explained = tangent@np.linalg.lstsq(tangent,error,rcond=1e-10)[0]
    row['direction_tangent_explained_squared_error'] = float(1-np.sum((error-explained)**2)/np.sum(error**2))
    row['remaining_after_tangent_mean_seconds'] = float(np.mean(abs((error-explained)*pred[:,1]*30)))
    top = np.argsort(abs(delta[:,1]))[-12:][::-1]
    row['largest_time_errors'] = [dict(sample_id=str(TEST.sample_id.iloc[k]),
            time_difference_seconds=float(delta[k,1]*60),
            cubic_clipped=bool(boundary[k]), core_clipped=bool(core_boundary[k])) for k in top]
    records[name]=row
    table = XT.copy()
    table.insert(0,'sample_id',TEST.sample_id.to_numpy())
    table['iron_difference']=delta[:,0]
    table['time_difference_seconds']=delta[:,1]*60
    table['cubic_clipped']=boundary
    table['core_clipped']=core_boundary
    table.to_csv(out/f'{name}_rows.csv', index=False)
(out/'diagnosis.json').write_text(json.dumps(records,indent=2),'utf-8')
print(json.dumps(records,indent=2))
