"""Post-prediction scorer boundary for v25 packets.

This process is intentionally separate from training. It is the only v25
component allowed to read hold labels. It accepts a prediction NPZ containing
global hold indices and candidate predictions, then reads canonical y solely
for metric computation. It never writes training checkpoints or alters model
selection state.
"""
from __future__ import annotations
import argparse, hashlib, json, time
from pathlib import Path
import numpy as np

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def wmape(y,p):
    y=np.asarray(y,float); p=np.asarray(p,float)
    if y.shape!=p.shape or y.ndim!=2 or y.shape[1]!=2: raise ValueError('shape')
    return np.abs(y-p).sum(0)/np.maximum(np.abs(y).sum(0),1e-12)
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--dataset',type=Path,required=True); ap.add_argument('--pred',type=Path,required=True); ap.add_argument('--out',type=Path,required=True); a=ap.parse_args()
    t=time.time(); d=np.load(a.dataset,allow_pickle=False); q=np.load(a.pred,allow_pickle=False)
    idx=np.asarray(q['fold_hold_global'],dtype=np.int64); cand=np.asarray(q['candidate_pred'],float)
    parent=np.asarray(q['parent_query'],float) if 'parent_query' in q.files else None
    y=np.asarray(d['y'][idx],float)
    if len(np.unique(idx))!=len(idx) or np.any(idx<0) or np.any(idx>=len(d['y'])): raise ValueError('bad_hold_index')
    if cand.shape!=y.shape or not np.isfinite(cand).all() or (cand<=0).any(): raise ValueError('bad_candidate')
    c=wmape(y,cand); out={'schema':'sealed_hold_score_v25','status':'COMPLETED','dataset_sha256':sha(a.dataset),'prediction_sha256':sha(a.pred),'hold_idx_sha256':hashlib.sha256(idx.tobytes()).hexdigest(),'rows':len(idx),'candidate_wmape':c.tolist(),'parent_wmape':None if parent is None else wmape(y,parent).tolist(),'gain_vs_parent':None if parent is None else (wmape(y,parent)-c).tolist(),'hold_labels_used_only_post_prediction':True,'seconds':time.time()-t}
    a.out.parent.mkdir(parents=True,exist_ok=True); a.out.write_text(json.dumps(out,indent=2,sort_keys=True),encoding='utf8'); print(json.dumps(out,indent=2))
if __name__=='__main__': main()
