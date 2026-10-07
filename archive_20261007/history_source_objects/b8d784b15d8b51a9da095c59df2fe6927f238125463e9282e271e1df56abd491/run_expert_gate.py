import sys, json, time, hashlib
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0,str(Path(__file__).parent/'v20y_source'))
from v20y_model import V20Y

ROOT=Path(__file__).parent
pkg=ROOT/'remote_package'; z=np.load(pkg/'dataset.npz',allow_pickle=True); X=z['X']; y=z['y']; names=z['names'].tolist(); ids=z['ids']
W=[]
for d in range(3):
 q=np.load(pkg/f'parents_w07/dev{d}/predictions.npz'); W.append(q)

def df(ix):
 a=pd.DataFrame(X[ix],columns=names); a['tap_iron']=y[ix,0]; a['tap_time_len']=y[ix,1]; a['sample_id']=[str(v) for v in ids[ix]]; return a

def wm(y,p): return np.abs(y-p).sum(0)/np.abs(y).sum(0)
summary=[]
for d in range(3):
 q=W[d]; tr=q['train_idx']; va=q['valid_idx']; st=q['selection_train_idx']; sv=q['selection_valid_idx'];
 t=time.time(); gate=V20Y().fit(df(st)); gp=gate.parents(df(sv)); yy=y[sv]
 # nonnegative simplex candidates grid over expert e,a,parent; choose both target weighted normalized sum with hard gate
 base_sel=q['selection_valid_pred']; ex=np.stack([base_sel,gp[0],gp[1]],1) # n,3,2
 best=(1e9,None)
 for wi in np.linspace(0,1,21):
  for wa in np.linspace(0,1-wi,21):
   ww=np.array([1-wi-wa,wi,wa]); pp=np.einsum('j,njk->nk',ww,ex); gain=wm(yy,base_sel)-wm(yy,pp)
   if np.all(gain>0) and gain.sum()<best[0]: best=(gain.sum(),ww)
 weights=np.array([1.,0.,0.]) if best[1] is None else best[1]
 full=V20Y().fit(df(tr)); ep=full.parents(df(va)); base=q['valid_pred']; ev=np.stack([base,ep[0],ep[1]],1); pred=np.einsum('j,njk->nk',weights,ev); gains=wm(y[va],base)-wm(y[va],pred)
 rec={'dev':d,'weights':weights.tolist(),'inner_gate':best[1] is not None,'inner_gain_sum':None if best[1] is None else best[0],'gain_vs_w07':gains.tolist(),'wmape_parent':wm(y[va],base).tolist(),'wmape_candidate':wm(y[va],pred).tolist(),'seconds':time.time()-t}
 summary.append(rec); (ROOT/f'dev{d}_expert_gate_predictions.npz').unlink(missing_ok=True); np.savez(ROOT/f'dev{d}_expert_gate_predictions.npz',valid_idx=va,pred=pred,base=base)
 print(json.dumps(rec),flush=True)
res={'status':'COMPLETED_SCREENING','method':'v20y_internal_expert_nonnegative_gate','folds':summary,'all_folds_both_positive':all(np.all(np.array(r['gain_vs_w07'])>0) for r in summary),'mean_gain':np.mean([r['gain_vs_w07'] for r in summary],axis=0).tolist(),'source':'v20y_source copied from sealed canonical source','test_labels_used':False}
(ROOT/'EXPERT_GATE_RESULT.json').write_text(json.dumps(res,indent=2),encoding='utf-8')


