import os,json,hashlib,random
from pathlib import Path
import numpy as np, torch
from torch import nn
ROOT=Path(r"D:\AI+钢铁4\research\dual_oof5_v1"); ROOT.mkdir(parents=True,exist_ok=True)
DATA=Path(r"D:\AI+钢铁3\research\cross_project_diagnosis_20261004\cj_om_v1\run_if_gated\remote_package\dataset.npz")
PARENT=DATA.parent/'parents_w07'
Z=np.load(DATA,allow_pickle=True); X=Z['X'].astype(np.float32); y=Z['y'].astype(np.float32)
def wmape(a,b): return np.sum(np.abs(a-b),axis=0)/np.sum(np.abs(a),axis=0)
def derive(x):
 def ratio(a,b): return a/(np.abs(b)+1e-6)
 return np.column_stack([x,ratio(x[:,11],x[:,1]+x[:,2]),ratio(x[:,3],x[:,0]),ratio(x[:,19],x[:,5]+x[:,20]),x[:,4]*x[:,14],ratio(x[:,17],x[:,18])]).astype(np.float32)
X2=derive(X)
def robust(a):
 med=np.median(a,axis=0); mad=np.median(np.abs(a-med),axis=0)*1.4826; mad=np.where(mad>1e-6,mad,1.0); return med.astype(np.float32),mad.astype(np.float32)
results=[]
for dev in range(3):
 d=ROOT/f'dev{dev}'; d.mkdir(exist_ok=True)
 pp=np.load(PARENT/f'dev{dev}'/'predictions.npz',allow_pickle=True); tr=pp['train_idx'].astype(int); va=pp['valid_idx'].astype(int); parent=pp['valid_pred'].astype(np.float32)
 med,scale=robust(X2[tr]); xx=(X2-med)/scale
 yt=np.log(np.maximum(y,1e-4*np.median(y[tr],axis=0))).astype(np.float32); tmed=np.median(yt[tr],axis=0); tscale=np.median(np.abs(yt[tr]-tmed),axis=0)*1.4826; tscale=np.where(tscale>1e-6,tscale,1.0).astype(np.float32)
 level=.5*(yt[:,0]+yt[:,1]); contrast=yt[:,1]-yt[:,0]; q=np.column_stack([level,contrast]).astype(np.float32)
 qmed=np.median(q[tr],axis=0); qscale=np.median(np.abs(q[tr]-qmed),axis=0)*1.4826; qscale=np.where(qscale>1e-6,qscale,1.0).astype(np.float32); qn=(q-qmed)/qscale
 torch.manual_seed(260927+dev); np.random.seed(260927+dev); random.seed(260927+dev); torch.use_deterministic_algorithms(True)
 model=nn.Sequential(nn.Linear(xx.shape[1],32),nn.SiLU(),nn.Linear(32,32),nn.SiLU(),nn.Linear(32,2)).float()
 opt=torch.optim.Adam(model.parameters(),lr=.001)
 def pred(indices):
  with torch.no_grad(): o=model(torch.from_numpy(xx[indices])).numpy()
  lev=o[:,0]*qscale[0]+qmed[0]; con=o[:,1]*qscale[1]+qmed[1]; logs=np.column_stack([lev-.5*con,lev+.5*con]); return np.exp(logs)
 curves=[]
 for step in range(501):
  if step in (0,100,200,300,400,500):
   pr=pred(va); m=wmape(y[va],pr); mt=wmape(y[tr],pred(tr)); curves.append({'step':step,'valid_wmape':m.tolist(),'train_wmape':mt.tolist()})
   torch.save({'model':model.state_dict(),'optimizer':opt.state_dict(),'step':step,'numpy_rng':np.random.get_state(),'torch_rng':torch.get_rng_state()},d/f'checkpoint_{step:04d}.pt')
  if step==500: break
  idx=np.random.default_rng(260927+dev+step).integers(0,len(tr),128); xb=torch.from_numpy(xx[tr[idx]]).requires_grad_(True); qb=torch.from_numpy(qn[tr[idx]])
  opt.zero_grad(); out=model(xb); lev=out[:,0]*qscale[0]+qmed[0]; con=out[:,1]*qscale[1]+qmed[1]; logs=torch.stack([lev-.5*con,lev+.5*con],1); yp=torch.exp(logs); true=torch.from_numpy(y[tr[idx]]); loss=((yp-true).abs()/torch.from_numpy(np.median(y[tr],axis=0))).mean()+.1*torch.abs(out-qb).mean()
  g=torch.autograd.grad(out[:,1].sum(),xb,create_graph=True)[0]; loss=loss+.01*(g[:,22].square().mean()+g[:,26].square().mean()); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),5.0); opt.step()
 pr=pred(va); m=wmape(y[va],pr); gain=wmape(y[va],parent)-m
 out={'dev':dev,'train_rows':len(tr),'valid_rows':len(va),'wmape_parent':wmape(y[va],parent).tolist(),'wmape_candidate':m.tolist(),'gain_vs_parent':gain.tolist(),'curves':curves,'config':{'seed':260927+dev,'updates':500,'lr':.001,'derived_channels':5}}
 (d/'RESULT.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8'); results.append(out)
summary={'schema':'dual_target_representation_result_v1','status':'COMPLETED','folds':results,'all_folds_both_positive':all(all(g>0 for g in r['gain_vs_parent']) for r in results),'mean_gain':np.mean([r['gain_vs_parent'] for r in results],axis=0).tolist()}
(ROOT/'RESULT.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'all_folds_both_positive':summary['all_folds_both_positive'],'mean_gain':summary['mean_gain']},ensure_ascii=False))

