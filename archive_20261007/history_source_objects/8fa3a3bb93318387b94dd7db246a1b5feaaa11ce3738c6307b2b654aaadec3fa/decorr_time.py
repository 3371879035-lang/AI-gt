import numpy as np, sys
sys.path.insert(0, r"Z:\driver")
import verified_eval as VE
from _common import load_all
X,names,Y,parent_t,cover,folds,n=load_all()
MS,M6,MEM,MDV,PARTS = VE._build()
y = Y[VE.SUB,1]
R = MEM - y            # (29, m) residuals
C = np.corrcoef(R)
off = C[~np.eye(len(C),dtype=bool)]
print("members=%d rows=%d" % MEM.shape)
print("residual corr: min %.4f  mean %.4f  max %.4f" % (off.min(), off.mean(), off.max()))
iu = np.triu_indices(len(C),1)
pairs = sorted(zip(C[iu], iu[0], iu[1]))[:8]
print("lowest-corr pairs:")
for c,i,j in pairs:
    m_i = np.abs(MEM[i]-y).mean(); m_j = np.abs(MEM[j]-y).mean()
    blend = np.abs(0.5*(MEM[i]+MEM[j])-y).mean()
    print("  %s/%s corr %.4f | MAE %.4f / %.4f -> 50/50 %.4f (gain %+.4f)" % (MS[i],MS[j],c,m_i,m_j,blend, blend-min(m_i,m_j)))
print("best single member MAE %.4f | all-29 mean %.4f | MDV %.4f | parent(M6) %.4f" % (
    min(np.abs(MEM[i]-y).mean() for i in range(len(MEM))), np.abs(MEM.mean(0)-y).mean(), np.abs(MDV-y).mean(), np.abs(M6-y).mean()))
# median vs mean of all members
print("all-29 median MAE %.4f" % np.abs(np.median(MEM,0)-y).mean())
