from env17 import *
m=joblib.load(R16/'outputs/model16.joblib')
from lattice17 import LatticePosterior17
for ref in [m.base.time,m.base.iron]:
 print(type(ref),ref.features,ref.kinds,'p',ref.p,'c',ref.c)
for target in ['time','iron']:
 l=LatticePosterior17(target=target,shape='lattice',grid=.005,spread=0,offset=True).fit(X,Y,m.predict(X),getattr(m.base,target),CTX)
 print(target,l.diagnostics)
