import pathlib,json,sys
import numpy as np
AI2=pathlib.Path(r'D:\AI+钢铁2\research\20261002_until22'); ROOT=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(AI2/'user_requested_E235'/'MODEL_REPRODUCTION')); from warm_sharpness import JointExperts
def metric(y,p):
 w=np.abs(y-p).sum(0)/np.abs(y).sum(0);return {'wmape_iron':float(w[0]),'wmape_time':float(w[1]),'score':float(100-50*w.sum()),'mae_time':float(np.abs(y[:,1]-p[:,1]).mean())}
def main():
 z=np.load(AI2/'data'/'dataset.npz',allow_pickle=True);X=z['X'].astype(float);y=z['y'].astype(float);rows=[]
 for d in range(3):
  pm=np.load(AI2/'data'/'parents_w07'/f'dev{d}'/'predictions.npz'); pv=np.load(AI2/'artifacts'/f'E235_WarmExpertSharpness__dev{d}'/'predictions.npz');ti=pm['train_idx'].astype(int);vi=pm['valid_idx'].astype(int);m=JointExperts.load(str(AI2/'artifacts'/f'E235_WarmExpertSharpness__dev{d}'/'model.pt')); e_tr=m.predict(X[ti],pm['train_oof']);e_va=m.predict(X[vi],pm['valid_pred']);w_tr=pm['train_oof'];w_va=pm['valid_pred']; assert np.allclose(e_va,pv['pred'],atol=1e-12)
  diff=e_tr[:,1]-w_tr[:,1]; target=y[ti,1]-w_tr[:,1]; denom=float(diff@diff); alpha=float((diff@target)/denom) if denom else 1.; alpha=float(np.clip(alpha,0.,1.)); out_tr=w_tr.copy();out_va=w_va.copy();out_tr[:,1]=w_tr[:,1]+alpha*diff;out_va[:,1]=w_va[:,1]+alpha*(e_va[:,1]-w_va[:,1]); rows.append({'fold':f'dev{d}','alpha_fit_train':alpha,'w07_valid':metric(y[vi],w_va),'e235_valid':metric(y[vi],e_va),'blend_valid':metric(y[vi],out_va),'delta_vs_e235':metric(y[vi],out_va)['score']-metric(y[vi],e_va)['score']})
 out={'schema':'e235_w07_fixed_scalar_blend_v1','structure':'one convex Time scalar fit on fold FIT only; Iron exact W07/E235 parent','rows':rows,'candidate':False,'official_score':None};ROOT.mkdir(parents=True,exist_ok=True);(ROOT/'PARENT_BLEND_PROBE.json').write_text(json.dumps(out,ensure_ascii=False,indent=2));print(json.dumps(out,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
