import time, numpy as np, traceback
t0=time.time()
try:
    from tabpfn import TabPFNRegressor
    print("import ok", flush=True)
    rng=np.random.RandomState(0)
    X=rng.normal(size=(300,21)); y=rng.normal(size=300)
    m=TabPFNRegressor()
    print("constructed (weights not yet loaded) %.0fs"%(time.time()-t0), flush=True)
    m.fit(X,y)
    print("fit done %.0fs"%(time.time()-t0), flush=True)
    p=m.predict(X[:20])
    print("predict ok, mean %.4f  %.0fs"%(float(np.mean(p)),time.time()-t0), flush=True)
except Exception as e:
    print("ERROR:", type(e).__name__, str(e)[:600], flush=True)
    traceback.print_exc()