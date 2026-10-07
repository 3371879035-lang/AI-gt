import time, numpy as np
t0=time.time()
from tabpfn import TabPFNRegressor
rng=np.random.RandomState(0)
X=rng.normal(size=(400,21)); y=X[:,0]*3+rng.normal(size=400)
m=TabPFNRegressor(model_path=r"Z:\models\tabpfn-v2.5-regressor-v2.5_default.ckpt", device="cpu", ignore_pretraining_limits=True, random_state=0)
m.fit(X[:300],y[:300]); print("fit %.0fs"%(time.time()-t0),flush=True)
for ot in ("mean","median"):
    try:
        p=m.predict(X[300:], output_type=ot); print("  output_type=%s ok  MAE %.4f  (%.0fs)"%(ot,float(np.abs(p-y[300:]).mean()),time.time()-t0),flush=True)
    except Exception as e: print("  output_type=%s FAIL %s"%(ot,str(e)[:120]),flush=True)