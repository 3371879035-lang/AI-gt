import pathlib,sys,json,hashlib
import numpy as np
AI2=pathlib.Path(r"D:\AI+钢铁2\research\20261002_until22"); ROOT=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(AI2/'user_requested_E235'/'MODEL_REPRODUCTION')); from warm_sharpness import JointExperts
def metric(y,p):
 w=np.abs(y-p).sum(0)/np.abs(y).sum(0);return {'wmape_iron':float(w[0]),'wmape_time':float(w[1]),'score':float(100-50*w.sum()),'mae_time':float(np.abs(y[:,1]-p[:,1]).mean())}
def bank_coupling(m,x):
 import torch
 ins=m.network.inputs(np.asarray(x,float))
 with torch.no_grad():
  v=m.network.values(ins); c=m.network.coupling(v/m.loss_scale).squeeze(1)
 return v.numpy().astype(float),c.numpy().astype(float)
def main():
 z=np.load(AI2/'data'/'dataset.npz',allow_pickle=True);X=z['X'].astype(float);y=z['y'].astype(float);rows=[]
 for d in range(3):
  tag=f'dev{d}';pm=np.load(AI2/'data'/'parents_w07'/tag/'predictions.npz');pv=np.load(AI2/'artifacts'/f'E235_WarmExpertSharpness__{tag}'/'predictions.npz');m=JointExperts.load(str(AI2/'artifacts'/f'E235_WarmExpertSharpness__{tag}'/'model.pt'))
  ti=pm['train_idx'].astype(int);vi=pm['valid_idx'].astype(int);bt,ct=bank_coupling(m,X[ti]);bv,cv=bank_coupling(m,X[vi]);pt=m.predict(X[ti],pm['train_oof']);pv0=m.predict(X[vi],pm['valid_pred']);assert np.array_equal(vi,pv['valid_idx']) and np.allclose(pv0,pv['pred'],rtol=0,atol=0)
  # fixed train-only orthogonalization: disagreement bank against intercept, parent time, and E235 coupling output
  def ortho_train(b,p,c):
   q=b-b.mean(1,keepdims=True); A=np.column_stack([np.ones(len(q)),p[:,1],c]); coef=np.linalg.lstsq(A,q,rcond=None)[0]; R=q-A@coef; sc=R.std(0);sc[sc<1e-12]=1.; return R/sc,sc,coef
  def ortho_apply(b,p,c,sc,coef):
   q=b-b.mean(1,keepdims=True); A=np.column_stack([np.ones(len(q)),p[:,1],c]); return (q-A@coef)/sc
  Qt,sc,Q=ortho_train(bt,pt,ct); Qv=ortho_apply(bv,pv0,cv,sc,Q)
  r=y[ti,1]-pt[:,1]; beta=np.linalg.solve(Qt.T@Qt+0.01*np.eye(Qt.shape[1]),Qt.T@r)
  nt=pt.copy();nv=pv0.copy();nt[:,1]+=Qt@beta;nv[:,1]+=Qv@beta
  rows.append({'fold':tag,'base_train':metric(y[ti],pt),'new_train':metric(y[ti],nt),'base_valid':metric(y[vi],pv0),'new_valid':metric(y[vi],nv),'delta_valid_score':metric(y[vi],nv)['score']-metric(y[vi],pv0)['score'],'rank':int(np.linalg.matrix_rank(Qt))})
 out={'schema':'e235_orthogonal_disagreement_residual_v1','rows':rows,'lambda':0.01,'orthogonal_basis':['intercept','parent_time','existing_E235_coupling'],'candidate':False,'official_score':None}
 ROOT.mkdir(parents=True,exist_ok=True);(ROOT/'ORTHO_PROBE.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(out,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
