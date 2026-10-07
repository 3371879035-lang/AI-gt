import pathlib,json
import numpy as np
AI2=pathlib.Path(r'D:\AI+钢铁2\research\20261002_until22'); ROOT=pathlib.Path(__file__).resolve().parent
def metric(y,p):
 w=np.abs(y-p).sum(0)/np.abs(y).sum(0); return {'wmape_iron':float(w[0]),'wmape_time':float(w[1]),'score':float(100-50*w.sum()),'mae_time':float(np.abs(y[:,1]-p[:,1]).mean())}
def main():
 z=np.load(AI2/'data'/'dataset.npz',allow_pickle=True);X=z['X'].astype(float);y=z['y'].astype(float);rows=[]
 for d in range(3):
  pm=np.load(AI2/'data'/'parents_w07'/f'dev{d}'/'predictions.npz'); pv=np.load(AI2/'artifacts'/f'E235_WarmExpertSharpness__dev{d}'/'predictions.npz');ti=pm['train_idx'].astype(int);vi=pm['valid_idx'].astype(int);base_tr=pv # placeholder
  sys=__import__('sys');sys.path.insert(0,str(AI2/'user_requested_E235'/'MODEL_REPRODUCTION'));from warm_sharpness import JointExperts
  m=JointExperts.load(str(AI2/'artifacts'/f'E235_WarmExpertSharpness__dev{d}'/'model.pt'));pt=m.predict(X[ti],pm['train_oof']);pv0=m.predict(X[vi],pm['valid_pred']);assert np.allclose(pv0,pv['pred'],atol=1e-12)
  mu=X[ti].mean(0);sd=X[ti].std(0);sd[sd<1e-12]=1;A=(X[ti]-mu)/sd;B=(X[vi]-mu)/sd; # fixed ridge and intercept column
  A=np.column_stack([np.ones(len(A)),A]);B=np.column_stack([np.ones(len(B)),B]);lam=1.0;beta=np.linalg.solve(A.T@A+lam*np.eye(A.shape[1]),A.T@(y[ti,1]-pt[:,1]));nt=pt.copy();nv=pv0.copy();nt[:,1]+=A@beta;nv[:,1]+=B@beta
  rows.append({'fold':f'dev{d}','base_valid':metric(y[vi],pv0),'new_valid':metric(y[vi],nv),'delta_valid_score':metric(y[vi],nv)['score']-metric(y[vi],pv0)['score'],'beta_norm':float(np.linalg.norm(beta))})
 out={'schema':'e235_raw22_linear_residual_v1','lambda':1.0,'rows':rows,'candidate':False,'official_score':None};ROOT.mkdir(parents=True,exist_ok=True);(ROOT/'LINEAR_PROBE.json').write_text(json.dumps(out,ensure_ascii=False,indent=2));print(json.dumps(out,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
