import sys, numpy as np
sys.path.insert(0,r'D:\AI+钢铁\work\rrsi')
import run_rrsi as R
V7A=np.zeros((R.n,2))
for k in range(5): V7A[R.cache['s0_f%d_va'%k]]=R.cache['s0_f%d_V7A'%k]
tr_=R.RAW['s0_time_base']
for tag,tp in [('正确 0.25*V7A+0.75*K',0.25*V7A[:,1]+0.75*tr_),('我的实现 0.75*V7A+0.25*K',0.75*V7A[:,1]+0.25*tr_)]:
    m=R.metrics(R.y,np.column_stack([V7A[:,0],tp]))
    print('  %-24s time %.5f -> 分 %.4f'%(tag,m['wmape_time'],m['score']))
