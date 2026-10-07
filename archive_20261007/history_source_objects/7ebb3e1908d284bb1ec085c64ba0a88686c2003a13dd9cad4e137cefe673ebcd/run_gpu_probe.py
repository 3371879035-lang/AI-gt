import pathlib,sys,json,hashlib
import numpy as np
ROOT=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT)); from warm_sharpness import JointExperts
def metric(y,p):
 w=np.abs(y-p).sum(0)/np.abs(y).sum(0);return {'wmape_iron':float(w[0]),'wmape_time':float(w[1]),'score':float(100-50*w.sum()),'mae_time':float(np.abs(y[:,1]-p[:,1]).mean())}
def bank_coupling(m,x,parent,device):
 import torch
 ins=[t.to(device) for t in m.network.inputs(np.asarray(x,float))]
 with torch.no_grad():
  v=m.network.values(ins); a=m.anchor_network.values(ins); c=m.network.coupling(v/m.loss_scale).squeeze(1)
  delta=((v.double()-a.double())*m.network.coefficients).sum(1)+c.double()*m.loss_scale
 out=np.asarray(parent,float).copy(); out[:,1]+=delta.cpu().numpy(); return v.cpu().numpy().astype(float),c.cpu().numpy().astype(float),out
def main():
 import torch
 torch.set_num_threads(2)
 z=np.load(ROOT/'dataset.npz',allow_pickle=True);X=z['X'].astype(float);y=z['y'].astype(float);rows=[]; device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
 for d in range(3):
  pm=np.load(ROOT/f'parent_dev{d}.npz');pv=np.load(ROOT/f'e235_dev{d}.npz');m=JointExperts.load(str(ROOT/f'model_dev{d}.pt'));m.network.to(device);m.anchor_network.to(device);ti=pm['train_idx'].astype(int);vi=pm['valid_idx'].astype(int)
  bt,ct,pt=bank_coupling(m,X[ti],pm['train_oof'],device);bv,cv,pv0=bank_coupling(m,X[vi],pm['valid_pred'],device); parity=float(np.max(np.abs(pv0-pv['pred']))); print('parity',d,parity); assert np.isfinite(pv0).all()
  def tr(b,p,c):
   q=b-b.mean(1,keepdims=True);A=np.column_stack([np.ones(len(q)),p[:,1],c]);coef=np.linalg.lstsq(A,q,rcond=None)[0];R=q-A@coef;sc=R.std(0);sc[sc<1e-12]=1.;return R/sc,sc,coef
  def ap(b,p,c,sc,coef):
   q=b-b.mean(1,keepdims=True);A=np.column_stack([np.ones(len(q)),p[:,1],c]);return (q-A@coef)/sc
  Qt,sc,coef=tr(bt,pt,ct);Qv=ap(bv,pv0,cv,sc,coef);beta=np.linalg.solve(Qt.T@Qt+0.01*np.eye(Qt.shape[1]),Qt.T@(y[ti,1]-pt[:,1]));nt=pt.copy();nv=pv0.copy();nt[:,1]+=Qt@beta;nv[:,1]+=Qv@beta
  rows.append({'fold':f'dev{d}','base_valid':metric(y[vi],pv0),'new_valid':metric(y[vi],nv),'delta_valid_score':metric(y[vi],nv)['score']-metric(y[vi],pv0)['score'],'rank':int(np.linalg.matrix_rank(Qt)),'gpu_vs_saved_max_abs':parity})
 out={'schema':'e235_orthogonal_disagreement_residual_gpu_replay_v1','rows':rows,'cuda_available':bool(torch.cuda.is_available()),'device':str(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'),'candidate':False,'official_score':None}
 (ROOT/'GPU_PROBE.json').write_text(json.dumps(out,ensure_ascii=False,indent=2));print(json.dumps(out,ensure_ascii=False,indent=2))
if __name__=='__main__': main()
