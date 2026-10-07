"""Iron CatBoost replicating codex's new_cat hyperparameters; LOO by dev fold + full refit export."""
import sys, os, json, time
import numpy as np
from pathlib import Path
D=Path("/root/autodl-tmp/kit/data")
OUT=Path("/root/autodl-tmp/kit/cat_iron"); OUT.mkdir(parents=True, exist_ok=True)
def load():
    import csv
    def feats(p):
        with p.open(encoding="utf-8-sig",newline="") as fh:
            r=csv.reader(fh); hdr=next(r); rows=[row for row in r if row]
        return np.array([[float(v) for v in row[1:]] for row in rows],dtype=np.float32)
    def labs(p):
        with p.open(encoding="utf-8-sig",newline="") as fh:
            r=csv.DictReader(fh); return np.array([[float(x["tap_iron"]),float(x["tap_time_len"])] for x in r],dtype=np.float32)
    return feats(D/"train_features.csv"), labs(D/"train_samples.csv"), feats(D/"test_features.csv")
def wmape(p,y): return float(np.abs(p-y).sum()/np.abs(y).sum())
def main():
    from catboost import CatBoostRegressor
    X,Y,XE=load()
    z=np.load(str(D/"yardstick.npz")); folds={k:z[k] for k in z.files}
    nseed=int(os.environ.get("NSEED","6")); shard=int(sys.argv[1]); nsh=int(sys.argv[2])
    PAR=dict(iterations=700,depth=3,learning_rate=0.035,l2_leaf_reg=10,loss_function="MAE",
             verbose=0,thread_count=int(os.environ.get("TC","8")),allow_writing_files=False)
    seeds=[101+i for i in range(nseed)][shard::nsh]
    res={}
    for fi in range(3):
        va=folds["dev%d_idx"%fi]; base=folds["dev%d_base"%fi][:,0]; yv=folds["dev%d_y"%fi][:,0]
        m=np.ones(len(X),bool); m[va]=False
        preds=[]
        for sd in seeds:
            t0=time.time()
            mdl=CatBoostRegressor(random_seed=sd,**PAR); mdl.fit(X[m],Y[m,0])
            preds.append(mdl.predict(X[va]))
            print("  fold%d seed%d MAE %.3f [%.0fs]"%(fi,sd,float(np.abs(preds[-1]-yv).mean()),time.time()-t0),flush=True)
        P=np.stack(preds)
        np.savez_compressed(str(OUT/("fold%d_seeds.npz"%fi)),preds=P,base=base,y=yv)
        ens={'mean':P.mean(0),'median':np.median(P,0)}
        for nm,p in ens.items():
            c=p-(p.mean()-base.mean())
            gains={w:float(wmape(base,yv)-wmape((1-w)*base+w*c,yv)) for w in (0.1,0.2,0.3,0.4,0.5)}
            bw=max(gains,key=gains.get)
            rho=float(np.corrcoef(p-base,yv-base)[0,1])
            res.setdefault(nm,{})['fold%d'%fi]={'mae':float(np.abs(p-yv).mean()),'wmape':wmape(p,yv),
                'inc_mae':float(np.abs(base-yv).mean()),'inc_wmape':wmape(base,yv),
                'best_w':bw,'gain':gains[bw],'gains':gains,'err_proxy_corr':rho}
            print("RESULT %s fold%d: cand MAE %.3f WMAPE %.5f | inc MAE %.3f WMAPE %.5f | best w %.1f gain %+.5f corr %+.3f"%(
                nm,fi,res[nm]['fold%d'%fi]['mae'],res[nm]['fold%d'%fi]['wmape'],res[nm]['fold%d'%fi]['inc_mae'],
                res[nm]['fold%d'%fi]['inc_wmape'],bw,gains[bw],rho),flush=True)
    # full refit export (this shard's seeds)
    full=[]
    for sd in seeds:
        mdl=CatBoostRegressor(random_seed=sd,**PAR); mdl.fit(X,Y[:,0]); full.append(mdl.predict(XE))
    np.savez_compressed(str(OUT/("test_shard%d.npz"%shard)),preds=np.stack(full))
    print("shard %d done -> %s"%(shard,OUT/"test_shard%d.npz"%shard),flush=True)
if __name__=="__main__": main()