from __future__ import annotations
import json, os, hashlib
from pathlib import Path
import numpy as np
from catboost import CatBoostRegressor
ROOT=Path(r'D:\AI+钢铁4\research\overnight_cpu_20261005\catboost_latent_v1'); DATA=Path(r'D:\AI+钢铁4\research\dual_oof5_v1\remote_package\dataset.npz'); PARENT=Path(r'D:\AI+钢铁4\research\dual_oof5_v1\remote_package\parents_w07'); C=.35; SEED=260927

def wmape(p,y): return np.abs(p-y).sum(0)/np.abs(y).sum(0)
def feat(x,mu,sd):
 x=np.asarray(x,float); b=(x[:,:-1]-mu)/sd; c=lambda i:b[:,i:i+1]; e=1e-3
 d=[c(0)-c(1),c(2)-c(3),c(5)-c(6),c(8)-c(9),c(10)-c(11),c(0)/(np.abs(c(2))+e),c(4)/(np.abs(c(7))+e),c(12)/(np.abs(c(13))+e),c(17)/(np.abs(c(18))+e),c(19)/(np.abs(c(20))+e)]
 pairs=[b[:,i:i+1]*b[:,j:j+1] for i,j in ((0,3),(5,17),(7,20),(8,10),(9,20),(2,5))]
 return np.concatenate([b]+d+pairs+[(x[:,-1:]==1).astype(float),(x[:,-1:]==2).astype(float)],1)
def run(dev):
 z=np.load(DATA,allow_pickle=True); X=z['X'].astype(float); y=z['y'].astype(float); p=np.load(PARENT/f'dev{dev}/predictions.npz',allow_pickle=True); tr=p['train_idx'].astype(int); va=p['valid_idx'].astype(int); mu=X[tr,:-1].mean(0); sd=X[tr,:-1].std(0)+1e-6; A=feat(X[tr],mu,sd); B=feat(X[va],mu,sd); pp=p['train_oof'].astype(float); pv=p['valid_pred'].astype(float); yt=y[tr]; yv=y[va]
 du=np.log(yt[:,1])-np.log(pp[:,1]); dv=(np.log(yt[:,0])-C*np.log(yt[:,1]))-(np.log(pp[:,0])-C*np.log(pp[:,1])); T=np.column_stack([du,dv]); preds=[]
 for j in range(2):
  m=CatBoostRegressor(iterations=600,depth=6,learning_rate=.035,loss_function='RMSE',l2_leaf_reg=8.0,random_seed=SEED,thread_count=20,verbose=False,allow_writing_files=False)
  m.fit(A,T[:,j]); preds.append(m.predict(B))
 zhat=np.asarray(preds).T; du2=np.clip(zhat[:,0],-.03,.03); dv2=np.clip(zhat[:,1],-.03,.03); cand=np.column_stack([pv[:,0]*np.exp(dv2+C*du2),pv[:,1]*np.exp(du2)]); g=wmape(pv,yv)-wmape(cand,yv)
 return {'dev':dev,'wmape_parent':wmape(pv,yv).tolist(),'wmape_candidate':wmape(cand,yv).tolist(),'gain_vs_parent':g.tolist(),'both_positive':bool(np.all(g>1e-5))}
def main():
 outs=[]
 for d in range(3):
  r=run(d); outs.append(r); (ROOT/f'dev{d}.json').write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps(r,ensure_ascii=False),flush=True)
  if not r['both_positive']: break
 allpass=len(outs)==3 and all(r['both_positive'] for r in outs); result={'schema':'catboost_parent_latent_v1','status':'COMPLETED_OUTER_GATE' if allpass else 'COMPLETED_NO_CANDIDATE','folds':outs,'all_three_dual_positive':allpass,'official_feedback_used':False,'test_labels_used':False,'candidate_zip_created':False,'threads':20,'recipe':{'iterations':600,'depth':6,'learning_rate':.035,'l2_leaf_reg':8.0,'clip':.03}}
 (ROOT/'RESULT.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8'); (ROOT/'REFLECTION.json').write_text(json.dumps({'schema':'model_led_segment_reflection_v1','method':'catboost_parent_latent_v1','status':result['status'],'decision':'STOP_IF_ANY_FOLD_FAILS','folds':outs,'why':'A fixed nonlinear tree residual in parent-relative dual latent coordinates was tested with 20 CPU threads; it is distinct from MLP/CCA/GAMI/pool GRPO. No ZIP before all three dual folds pass.'},ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps({'status':result['status'],'folds':outs},ensure_ascii=False))
if __name__=='__main__':main()
