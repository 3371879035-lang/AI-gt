import numpy as np
from pathlib import Path
P=np.load(r'Z:\GPU_KIT\fttfull_pred.npy')
inc=np.array([float(x) for x in (Path(r'Z:\REPRO_KIT_POOL141')/'inputs'/'e235_iron.txt').read_text(encoding='utf-8').split()])
print("ftt test pred shape",P.shape,"iron mean %.3f sd %.3f  time mean %.3f"%(P[:,0].mean(),P[:,0].std(),P[:,1].mean()))
print("incumbent iron mean %.3f sd %.3f"%(inc.mean(),inc.std()))
print("corr(ftt_iron, inc) = %.4f   corr(ftt_iron_dev?, inc) ; max|d| raw = %.2f"%(np.corrcoef(P[:,0],inc)[0,1], np.abs(P[:,0]-inc).max()))
print("mean-shift needed: %.3f"%(inc.mean()-P[:,0].mean()))
for w in (0.05,0.1,0.2):
    b=(1-w)*inc+w*(P[:,0]-(P[:,0].mean()-inc.mean()))
    print("  w=%.2f -> max|d|=%.3f  sd=%.3f"%(w,np.abs(b-inc).max(),b.std()))
