from env18 import *
from scipy.stats import skew,kurtosis,pearsonr,spearmanr,normaltest
with threadpool_limits(1):
 c=load_cache(3,20261031,0);tr=c['tr'];va=c['va'];p=c['ptr'];y=Y[tr]
 r=np.log(y/p);ri=r.copy();ri[:,0]-=.38*ri[:,1]
 rows=[]
 for j in range(2):
  print('RES',j,'mean,std,skew,kurt',ri[:,j].mean(),ri[:,j].std(),skew(ri[:,j]),kurtosis(ri[:,j]),'quant',np.quantile(ri[:,j],[0,.001,.01,.05,.25,.5,.75,.95,.99,.999,1]))
  a=[]
  for col in X.columns:
   if col=='spout_no':continue
   x=X.iloc[tr][col].to_numpy();rho=pearsonr(x,ri[:,j]);rs=spearmanr(x,ri[:,j]);vh=pearsonr(x,ri[:,j]**2)
   a.append(dict(col=col,pearson=rho.statistic,rank=rs.statistic,variance=vh.statistic))
  print('CORRS',j,sorted(a,key=lambda a:abs(a['rank']),reverse=True)[:7]);rows.append(a)
 print('noise corr',np.corrcoef(r.T),np.corrcoef(ri.T))
 (ROOT18/'results/residual_diagnostics.json').write_text(json.dumps(rows,indent=2))
