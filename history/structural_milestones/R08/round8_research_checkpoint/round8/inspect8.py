from common8 import *
from scipy import stats
print('FEATURES',FEATURES)
print(D.describe().to_string())
m=joblib.load(PRE/'work/models/round7_model.joblib')
p=m.predict(X);o=OLD['5fold_20261031_round7']
print('in sample',metrics(Y,p),'oof',metrics(Y,o))
r=np.log(Y/o);rt=np.log(Y/p)
print('residual correlation',np.corrcoef(r.T))
for j in range(2):
 for name,rr in [('train',rt),('oof',r)]:
  print(name,j,'mean std skew kurt',rr[:,j].mean(),rr[:,j].std(),stats.skew(rr[:,j]),stats.kurtosis(rr[:,j]), 'quantiles', np.quantile(rr[:,j],[0,.001,.01,.025,.1,.25,.5,.75,.9,.975,.99,.999,1]))
for j in range(2):
 print('corr',j,sorted([(col,stats.pearsonr(X[col],r[:,j]).statistic,stats.pearsonr(X[col],r[:,j]**2).statistic) for col in FEATURES],key=lambda a:-abs(a[1])))
print('sample',D.head().to_string())
print('unique',X.nunique().to_dict())
