import json,time,sys
from pathlib import Path
import numpy as np,pandas as pd
sys.path.insert(0,str(Path(__file__).parent/'v20y_source'))
from v20y_model import V20Y
ROOT=Path(__file__).parent; PKG=ROOT/'remote_package'
z=np.load(PKG/'dataset.npz',allow_pickle=True);X=z['X'];y=z['y'];names=z['names'].tolist()
W=[np.load(PKG/f'parents_w07/dev{d}/predictions.npz') for d in range(3)]
def df(ix,with_y=True):
 f=pd.DataFrame(X[ix],columns=names);f['sample_id']=[str(i) for i in ix]
 if with_y:f['tap_iron']=y[ix,0];f['tap_time_len']=y[ix,1]
 return f
def wm(yt,p): return np.abs(yt-p).sum(0)/np.abs(yt).sum(0)
def joint_gain(yt,base,p): return wm(yt,base)-wm(yt,p)
def fit_weight(yt,base,cand):
 # Exact weighted-median minimizer for one shared nonnegative blend weight.
 delta=cand-base; knots=(yt-base)/np.where(np.abs(delta)>1e-12,delta,1.)
 weights=np.abs(delta)/np.maximum(np.mean(np.abs(yt),axis=0),1e-12)
 ok=np.abs(delta)>1e-12
 vals=[];ws=[]
 for j in range(2):
  vals.extend(knots[ok[:,j],j].tolist());ws.extend(weights[ok[:,j],j].tolist())
 if not vals:return 0.
 order=np.argsort(vals);v=np.asarray(vals)[order];w=np.asarray(ws)[order];return float(np.clip(v[np.searchsorted(np.cumsum(w),w.sum()/2)],0,1))
summary=[]
for d in range(3):
 q=W[d];tr=q['train_idx'];va=q['valid_idx'];st=q['selection_train_idx'];sv=q['selection_valid_idx']
 t=time.time();m=V20Y().fit(df(st));e,a=m.parents(df(sv,False));base=q['selection_valid_pred'];yt=y[sv]
 # fixed pressure regime: median of total_press_diff learned on selection train only
 pi=names.index('total_press_diff');thr=float(np.median(X[st,pi])); reg=(X[sv,pi]>=thr)
 best=None
 for expert,label in [(e,'E'),(a,'A')]:
  weights=[];pred=base.copy()
  for r in (False,True):
   mask=(reg==r)
   if mask.sum()<8: weights.append(0.);continue
   w=fit_weight(yt[mask],base[mask],expert[mask]);weights.append(w);pred[mask]=(1-w)*base[mask]+w*expert[mask]
  g=joint_gain(yt,base,pred)
  if np.all(g>0):
   score=float(g.sum());
   if best is None or score>best['score']:best={'label':label,'weights':weights,'score':score,'inner_gain':g.tolist()}
 if best is None:best={'label':'parent','weights':[0.,0.],'score':0.,'inner_gain':[0.,0.]}
 mf=V20Y().fit(df(tr));ef,af=mf.parents(df(va,False));parent=q['valid_pred'];pr=parent.copy()
 for r,w in zip((False,True),best['weights']):
  mask=(X[va,pi]>=thr)==r
  expert=ef if best['label']=='E' else af
  pr[mask]=(1-w)*parent[mask]+w*expert[mask]
 g=joint_gain(y[va],parent,pr)
 rec={'dev':d,'expert':best['label'],'regime_feature':'total_press_diff','threshold':thr,'weights':best['weights'],'inner_gain':best['inner_gain'],'outer_gain':g.tolist(),'wmape_parent':wm(y[va],parent).tolist(),'wmape_candidate':wm(y[va],pr).tolist(),'seconds':time.time()-t}
 summary.append(rec);np.savez_compressed(ROOT/f'dev{d}_conditional_gate_predictions.npz',valid_idx=va,pred=pr,parent=parent,threshold=thr,weights=np.array(best['weights']))
 print(json.dumps(rec),flush=True)
res={'status':'COMPLETED_SCREENING','method':'v20y_pressure_regime_conditional_nonnegative_gate','folds':summary,'all_folds_both_positive':all(np.all(np.array(r['outer_gain'])>0) for r in summary),'mean_gain':np.mean([r['outer_gain'] for r in summary],axis=0).tolist(),'test_labels_used':False,'threshold_learned_on_inner_train_only':True}
(ROOT/'CONDITIONAL_GATE_RESULT.json').write_text(json.dumps(res,indent=2),encoding='utf8')
