import numpy as np
# Reproduce the engine's surrogate shapes exactly as coded (v4 / v3.1):
for N in (20, 61, 100):
    A=np.random.randn(N, 61); r=np.random.randn(N)
    pr=[A@np.linalg.solve(A.T@A+al*np.eye(61), A.T@r) for al in (0.3,1.0,3.0)]
    preds=np.stack(pr)
    v=np.random.randn(61)
    try:
        p=preds@v; res="ok shape %s"%(p.shape,)
    except Exception as e:
        res="RAISES -> %s"%type(e).__name__
    print("N=%3d  preds.shape=%s  preds@v -> %s" % (N, preds.shape, res))
print()
print("=> engine's `sur['preds'] @ v` is only valid when N == 61 (number of ledger records).")
print("=> otherwise ValueError is swallowed by util()'s try/except -> returns 0.0 for EVERY candidate")
print("=> np.argmax(all zeros) == 0 -> the engine always ran the FIRST of the 28 proposals.")