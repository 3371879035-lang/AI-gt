"""Prepare fixed geometry once, solely from original training data and R16."""
import runtime
from runtime import X,Y,XT,TEST,load_base
from rng_state_recovery import training_only
from check_objective_normalization import NormalizedScoreCubic
from sklearn.preprocessing import StandardScaler
from copy import deepcopy
from pathlib import Path
import numpy as np,joblib,json,time

training_only();started=time.perf_counter()
root=Path('D:/AI钢铁/C17_rebuild/identified_seed170104_20261102');out=root/'fixed_training_geometry';out.mkdir()
base=load_base();target=np.log(Y[:,1]/base.predict(X)[:,1]);target-=target.mean()
probe=NormalizedScoreCubic(layout='native_response_time_iron')
probe.time,probe.iron=deepcopy(base.base.time),deepcopy(base.base.iron)
probe.scaler=StandardScaler().fit(probe.raw(X));z=np.clip(probe.scaler.transform(probe.raw(X)),-3,3)
vals,vecs=np.linalg.eigh(z.T@z/len(z));probe.rotation=(vecs/np.sqrt(.2+.8*np.maximum(vals,0)))@vecs.T
z=z@probe.rotation;low=np.c_[np.ones(len(z)),z];inv=np.linalg.solve(low.T@low+.01*np.eye(low.shape[1]),low.T)
zt=probe.coordinates(XT);lt=np.c_[np.ones(len(zt)),zt]
preserved=joblib.load(root/'formula_absolute_refit/model.joblib');p=base.predict(XT)
g=preserved.group.predict(XT)-preserved.time.predict(XT);h=preserved.curvature.predict(XT)
np.savez(out/'context.npz',z=z,low=low,inv=inv,target=target,z_test=zt,low_test=lt,
    base_time_test=p[:,1],group_delta_test=g,iron_test=p[:,0]*np.exp(.57*g-3*h),sample_ids=np.asarray(TEST.sample_id,dtype='U'))
joblib.dump(probe,out/'prediction_prototype.joblib',compress=3)
(out/'preparation.json').write_text(json.dumps(dict(seconds=time.perf_counter()-started,training_rows=len(X),
    source='Original training data with fixed saved R16',reference_csv_read=False,recovered_direction_vectors_used=False,
    contains_trained_cubic_directions=False),indent=2),'utf-8')
print(json.dumps(dict(seconds=time.perf_counter()-started,geometry_bytes=(out/'context.npz').stat().st_size)))
