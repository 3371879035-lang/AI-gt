import sys,json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
outer=Path(sys.argv[1]); featp=Path(sys.argv[2]); out=Path(sys.argv[3]); out.mkdir(parents=True,exist_ok=True)
df=pd.read_csv(outer); feat=pd.read_csv(featp); df=df.merge(feat,on='sample_id',how='left',validate='one_to_one'); assert df.filter(regex='^air_volume$').notna().all().all()
sp=df.spout.astype(float).to_numpy(); fold=df.fold.astype(int).to_numpy(); y=np.column_stack([df.true_iron.astype(float),df.true_time.astype(float).to_numpy()]); parent=np.column_stack([df.parent_iron.astype(float),df.parent_time.astype(float)])
num=[c for c in feat.columns if c!='sample_id']; X0=df[num].astype(float).to_numpy();
# append frozen parent predictions and one-hot spout; all fit-only official training columns
X=np.column_stack([X0,parent,(sp==1),(sp==2),(sp==3)])
def wmape(y,p): return float(np.abs(y-p).sum()/np.abs(y).sum())
def score(y,p): return 100-50*(float(np.abs(y[:,0]-p[:,0]).sum()/np.abs(y[:,0]).sum())+float(np.abs(y[:,1]-p[:,1]).sum()/np.abs(y[:,1]).sum()))
rows=[]
for held in sorted(np.unique(fold)):
 tr=fold!=held; te=~tr; pred=parent.copy()
 for t in range(2):
  m=HistGradientBoostingRegressor(max_iter=200,learning_rate=0.05,max_leaf_nodes=15,l2_regularization=1.0,random_state=137+t)
  m.fit(X[tr], y[tr,t]-parent[tr,t]); pred[te,t]+=m.predict(X[te])
 rows.append({'held_fold':int(held),'method':'hgb_parent_anchored_residual','iron_wmape':float(np.abs(y[te,0]-pred[te,0]).sum()/np.abs(y[te,0]).sum()),'time_wmape':float(np.abs(y[te,1]-pred[te,1]).sum()/np.abs(y[te,1]).sum()),'score':score(y[te],pred[te])})
 # parent same held
 rows.append({'held_fold':int(held),'method':'parent','iron_wmape':float(np.abs(y[te,0]-parent[te,0]).sum()/np.abs(y[te,0]).sum()),'time_wmape':float(np.abs(y[te,1]-parent[te,1]).sum()/np.abs(y[te,1]).sum()),'score':score(y[te],parent[te])})
res=pd.DataFrame(rows); summary=res.groupby('method',as_index=False)[['iron_wmape','time_wmape','score']].mean(); obj={'schema':'anchored_residual_hgb_oof_diagnostic_v1','outer_sha256':hashlib.sha256(outer.read_bytes()).hexdigest(),'features_sha256':hashlib.sha256(featp.read_bytes()).hexdigest(),'rows':int(len(df)),'methods':summary.to_dict(orient='records'),'fold_results':res.to_dict(orient='records'),'recipe':{'model':'HistGradientBoostingRegressor','max_iter':200,'learning_rate':0.05,'max_leaf_nodes':15,'l2_regularization':1.0,'random_state':137,'no_sweep':True},'selection_rule':'Accept only if every held fold is no worse than parent on both targets and mean improves; no query or official test labels used.','official_candidate':False}; (out/'HGB_OOF_RESULTS.json').write_text(json.dumps(obj,indent=2),encoding='utf-8'); print(json.dumps(obj,indent=2))
