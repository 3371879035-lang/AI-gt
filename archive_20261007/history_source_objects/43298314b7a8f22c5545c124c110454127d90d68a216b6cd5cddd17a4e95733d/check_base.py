import sys, time, numpy as np
sys.path.insert(0,r'D:\AI+钢铁\work\rrsi')
import run_rrsi as R
t0=time.time()
for seed in (0,99):
    b=R.assemble(seed,{})
    m=R.metrics(R.y,b)
    print('seed%d 基线(V10配方) iron %.5f time %.5f -> %.4f  (期望 96.3400 / 96.3373)  [%.0fs]'%(seed,m['wmape_iron'],m['wmape_time'],m['score'],time.time()-t0),flush=True)
