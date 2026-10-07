"""Retrieval-augmented residual model (self-trained, no external weights).
For each fold: retrieval corpus = other folds' rows; features = own X + kNN-aggregates of
(neighbour label, neighbour incumbent-residual, distances); target = incumbent residual."""
import sys, os, json, time
import numpy as np
from pathlib import Path
D=Path('/root/autodl-tmp/kit/data')
def load():
    import csv
    def feats(p):
        with p.open(encoding='utf-8-sig',newline='') as fh:
            r=csv.reader(fh); hdr=next(r); rows=[x for x in r if x]
        return np.array([[float(v) for v in x[1:]] for x in rows],dtype=np.float64)
    def labs(p):
        with p.open(encoding='utf-8-sig',newline='') as fh:
            r=csv.DictReader(fh); return np.array([[float(x['tap_iron']),float(x['tap_time_len'])] for x in r])
    return feats(D/'train_features.csv'),labs(D/'train_samples.csv')
X,Y=load()
z=np.load(str(D/'yardstick.npz')); folds={k:z[k] for k in z.files}
SCALE=(X.max(0)-X.min(0))+1e-9
def build_neighfeat(corpus_X, corpus_lab, corpus_res, qX, ks=(4,16,64)):
    out=[]; d2=((qX[:,None,:]-corpus_X[None,:,:])/SCALE[None,None,:])**2
    dd=np.sqrt(d2.sum(-1))                      # (nq, nc)
    order=np.argsort(dd,axis=1)
    for k in ks:
        idx=order[:,:k]
        nb_lab=corpus_lab[idx]                  # (nq,k,2)
        nb_res=corpus_res[idx]                  # (nq,k)
        nd=dd[np.arange(len(qX))[:,None],idx]
        f=np.concatenate([
            nb_lab[:,:,0].mean(1)[:,None], nb_lab[:,:,0].std(1)[:,None],
            nb_lab[:,:,1].mean(1)[:,None], nb_lab[:,:,1].std(1)[:,None],
            nb_res.mean(1)[:,None], nb_res.std(1)[:,None],
            nd.mean(1)[:,None], nd.min(1)[:,None],
        ],1)
        out.append(f)
    return np.concatenate(out,1)
res={}
for tgt,ti in (("iron",0),("time",1)):
    gains=[]; wmape_c=[]; wmape_i=[]
    for f in range(3):
        va=folds["dev%d_idx"%f]; yv=folds["dev%d_y"%f][:,ti]; base=folds["dev%d_base"%f][:,ti]
        others=np.concatenate([folds["dev%d_idx"%g] for g in range(3) if g!=f])
        cx=X[others]; cy=Y[others]; cres=(Y[others,ti]-np.concatenate([folds["dev%d_base"%g][:,ti] for g in range(3) if g!=f]))
        Ftr=build_neighfeat(cx,cy,cres,cx)
        Fva=build_neighfeat(cx,cy,cres,X[va])
        import lightgbm as lgb
        t0=time.time()
        m=lgb.LGBMRegressor(objective='regression_l1',n_estimators=600,learning_rate=0.03,num_leaves=31,
                            min_child_samples=20,n_jobs=8,random_state=7,verbose=-1)
        m.fit(np.hstack([cx,Ftr]),cres)
        pr=m.predict(np.hstack([X[va],Fva]))
        cand=base+pr
        wm_c=float(np.abs(cand-yv).sum()/np.abs(yv).sum()); wm_i=float(np.abs(base-yv).sum()/np.abs(yv).sum())
        c=cand-(cand.mean()-base.mean())
        bg=max(float(np.abs(base-yv).sum()/np.abs(yv).sum()-np.abs((1-w)*base+w*c-yv).sum()/np.abs(yv).sum()) for w in (0.1,0.2,0.3,0.5,0.8,1.0))
        wmape_c.append(wm_c); wmape_i.append(wm_i); gains.append(bg)
        np.savez_compressed('/root/autodl-tmp/kit/retr_%s_fold%d.npz'%(tgt,f),pred=cand,base=base,y=yv)
        print("%s fold%d: retrieval MAE %.3f (inc %.3f) WMAPE %.5f (inc %.5f) best_blend_gain %+.5f [%.0fs]"%(
            tgt,f,float(np.abs(cand-yv).mean()),float(np.abs(base-yv).mean()),wm_c,wm_i,bg,time.time()-t0),flush=True)
    res[tgt]={"mean_gain":float(np.mean(gains)),"min_gain":float(np.min(gains)),"gains":gains,
              "wmape_cand":wmape_c,"wmape_inc":wmape_i}
    print("SUMMARY %s: mean_gain %+.5f min_gain %+.5f"%(tgt,res[tgt]["mean_gain"],res[tgt]["min_gain"]),flush=True)
json.dump(res,open('/root/autodl-tmp/kit/retrieval_results.json','w'),indent=1)
print("DONE")