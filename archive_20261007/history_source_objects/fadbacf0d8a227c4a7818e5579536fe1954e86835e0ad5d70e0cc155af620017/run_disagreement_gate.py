import json,time,sys
from pathlib import Path
import numpy as np,pandas as pd
sys.path.insert(0,str(Path(__file__).parent/'v20y_source'))
from v20y_model import V20Y
ROOT=Path(__file__).parent;PKG=ROOT/'remote_package';z=np.load(PKG/'dataset.npz',allow_pickle=True);X=z['X'];y=z['y'];names=z['names'].tolist();W=[np.load(PKG/f'parents_w07/dev{d}/predictions.npz') for d in range(3)]
def df(ix,lab=True):
 f=pd.DataFrame(X[ix],columns=names);f['sample_id']=[str(i) for i in ix]
 if lab:f['tap_iron']=y[ix,0];f['tap_time_len']=y[ix,1]
 return f
def wm(yt,p):return np.abs(yt-p).sum(0)/np.abs(yt).sum(0)
def fitw(yt,b,c):
 d=c-b;ok=np.abs(d)>1e-12;vals=[];ws=[];scale=np.maximum(np.mean(np.abs(yt),axis=0),1e-12)
 for j in range(2):
  vals += (((yt[:,j]-b[:,j])/np.where(ok[:,j],d[:,j],1.))[ok[:,j]]).tolist();ws += (np.abs(d[:,j])[ok[:,j]]/scale[j]).tolist()
 if not vals:return 0.
 o=np.argsort(vals);v=np.asarray(vals)[o];w=np.asarray(ws)[o];return float(np.clip(v[np.searchsorted(np.cumsum(w),w.sum()/2)],0,1))
summary=[]
for d in range(3):
 q=W[d];tr,va,st,sv=q['train_idx'],q['valid_idx'],q['selection_train_idx'],q['selection_valid_idx'];t=time.time();m=V20Y().fit(df(st));e,a=m.parents(df(sv,False));base=q['selection_valid_pred'];yt=y[sv]
 disagreement=np.mean(np.abs(e-a)/np.maximum(np.abs(base),1e-9),axis=1);thr=float(np.median(disagreement));reg=disagreement>=thr;choices=[];pred=base.copy()
 for r in (False,True):
  mask=reg==r;best=None
  for ex,label in ((e,'E'),(a,'A')):
   if mask.sum()<8:continue
   w=fitw(yt[mask],base[mask],ex[mask]);pp=(1-w)*base[mask]+w*ex[mask];gain=wm(yt[mask],base[mask])-wm(yt[mask],pp)
   if np.all(gain>0) and (best is None or float(gain.sum())>best[0]):best=(float(gain.sum()),label,w,gain.tolist())
  if best is None:choices.append({'regime':int(r),'expert':'parent','weight':0.})
  else:
   ex=e if best[1]=='E' else a;pred[mask]=(1-best[2])*base[mask]+best[2]*ex[mask];choices.append({'regime':int(r),'expert':best[1],'weight':best[2],'gain':best[3]})
 inner=wm(yt,base)-wm(yt,pred);gate=bool(np.all(inner>0));
 if not gate:choices=[{'regime':0,'expert':'parent','weight':0.},{'regime':1,'expert':'parent','weight':0.}]
 mf=V20Y().fit(df(tr));ef,af=mf.parents(df(va,False));parent=q['valid_pred'];pr=parent.copy();ed=np.mean(np.abs(ef-af)/np.maximum(np.abs(parent),1e-9),axis=1);regv=ed>=thr
 for ch in choices:
  mask=regv==bool(ch['regime']);ex=ef if ch['expert']=='E' else af;pr[mask]=(1-ch['weight'])*parent[mask]+ch['weight']*ex[mask]
 og=wm(y[va],parent)-wm(y[va],pr);rec={'dev':d,'regime_feature':'relative_E_A_disagreement','threshold':thr,'choices':choices,'inner_gain':inner.tolist(),'inner_gate':gate,'outer_gain':og.tolist(),'wmape_parent':wm(y[va],parent).tolist(),'wmape_candidate':wm(y[va],pr).tolist(),'seconds':time.time()-t};summary.append(rec);np.savez_compressed(ROOT/f'dev{d}_disagreement_gate_predictions.npz',valid_idx=va,pred=pr,parent=parent);print(json.dumps(rec),flush=True)
res={'status':'COMPLETED_SCREENING','method':'v20y_relative_expert_disagreement_gate','folds':summary,'all_folds_both_positive':all(np.all(np.array(r['outer_gain'])>0) for r in summary),'mean_gain':np.mean([r['outer_gain'] for r in summary],axis=0).tolist(),'test_labels_used':False,'threshold_inner_train_only':True}
(ROOT/'DISAGREEMENT_GATE_RESULT.json').write_text(json.dumps(res,indent=2),encoding='utf8')
