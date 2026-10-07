import json,time,sys,importlib.util
from pathlib import Path
import numpy as np,pandas as pd
SRC=Path(__file__).parent/'v20y_source';sys.path.insert(0,str(SRC))
from v20y_model import V20Y
v16mod=importlib.import_module('v16_pipeline');v17mod=importlib.import_module('v17_pipeline')
ROOT=Path(__file__).parent;PKG=ROOT/'remote_package';z=np.load(PKG/'dataset.npz',allow_pickle=True);X=z['X'];y=z['y'];names=z['names'].tolist();W=[np.load(PKG/f'parents_w07/dev{d}/predictions.npz') for d in range(3)]
def df(ix,lab=True):
 f=pd.DataFrame(X[ix],columns=names);f['sample_id']=[str(i) for i in ix]
 if lab:f['tap_iron']=y[ix,0];f['tap_time_len']=y[ix,1]
 return f
def wm(yt,p):return np.abs(yt-p).sum(0)/np.abs(yt).sum(0)
def experts(m,D):
 out=m.parents(D);parts=v17mod.predict_v17(m.v17,D,True);v16=parts['V16'];bag=parts['bagged_raw'];v17=parts['V17'];
 # A fixed set of source-backed experts; all are full 2-target outputs.
 return {'parentE':out[0],'parentA':out[1],'V16':v16,'V17':v17,'IMQ':bag}
summary=[]
for d in range(3):
 q=W[d];tr,va,st,sv=q['train_idx'],q['valid_idx'],q['selection_train_idx'],q['selection_valid_idx'];t=time.time();m=V20Y().fit(df(st));es=experts(m,df(sv,False));base=q['selection_valid_pred'];yt=y[sv];cands=[]
 for name,p in es.items():
  gain=(wm(yt,base)-wm(yt,p)).tolist();cands.append({'expert':name,'inner_gain':gain})
 good=[c for c in cands if min(c['inner_gain'])>0];chosen=max(good,key=lambda c:sum(c['inner_gain']))['expert'] if good else 'parent'
 mf=V20Y().fit(df(tr));eo=experts(mf,df(va,False));parent=q['valid_pred'];pred=parent if chosen=='parent' else eo[chosen];og=(wm(y[va],parent)-wm(y[va],pred)).tolist()
 rec={'dev':d,'chosen':chosen,'candidates':cands,'outer_gain':og,'wmape_parent':wm(y[va],parent).tolist(),'wmape_candidate':wm(y[va],pred).tolist(),'seconds':time.time()-t};summary.append(rec);np.savez_compressed(ROOT/f'dev{d}_internal_source_experts.npz',valid_idx=va,pred=pred,parent=parent);print(json.dumps(rec),flush=True)
res={'status':'COMPLETED_SCREENING','method':'v20y_internal_v16_v17_imq_e_a_expert_selection','folds':summary,'all_folds_both_positive':all(np.all(np.array(r['outer_gain'])>0) for r in summary),'mean_gain':np.mean([r['outer_gain'] for r in summary],axis=0).tolist(),'test_labels_used':False,'expert_set':['parentE','parentA','V16','V17','IMQ']}
(ROOT/'INTERNAL_SOURCE_EXPERT_RESULT.json').write_text(json.dumps(res,indent=2),encoding='utf8')
