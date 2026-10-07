import numpy as np, sys, csv, time
sys.path.insert(0, r"Z:\driver")
from _common import load_all, REPO
from pathlib import Path
import lightgbm as lgb
from catboost import CatBoostRegressor
Z=Path("Z:/"); R=Z/"repro_repo"
X,names,Y,pt,cover,folds,n=load_all()
rows=list(csv.DictReader(open(REPO/"work/v20y_final_20260926/data/train_samples.csv",encoding="utf-8-sig")))
sp=np.array([int(r["spout_no"]) for r in rows],float).reshape(-1,1)
F=np.hstack([X,sp])
def parent_pred(f):
    if f=="dev2":
        p=np.load(R/"work/structural_dream_20260927_r11_logsmooth/runs/dev2/champion_development_reference.npz")["pred"]
        if p.shape[0]==len(folds[f]["valid"]): return p
    return np.load(R/("work/agent_dream_20260927_v4/evidence/r19b/%s/MATCHED.npz"%f))["baseline"]
for f in ("dev0","dev1"):
    va=np.asarray(folds[f]["valid"]); pool=np.setdiff1d(np.arange(n),va)
    yv=Y[va,0]; par=parent_pred(f)[:,0]; base=float(np.abs(par-yv).mean())
    print("\n=== %s: pool=%d rows (ALL rows except the %d valid) | champion-ref MAE %.4f" % (f,len(pool),len(va),base), flush=True)
    print("   n_train    cat_mae     lgb_l1    (MAE on the same %d valid rows)" % len(va), flush=True)
    for nn in (400,800,1200,1600,2065):
        rs=np.random.RandomState(11); sub=rs.permutation(pool)[:nn]
        t0=time.time()
        m1=CatBoostRegressor(loss_function="MAE",iterations=800,learning_rate=0.05,depth=6,l2_leaf_reg=3.0,verbose=0,
             thread_count=4,random_seed=7,allow_writing_files=False).fit(F[sub],Y[sub,0])
        m2=lgb.LGBMRegressor(objective="regression_l1",n_estimators=700,learning_rate=0.03,num_leaves=31,
             min_child_samples=20,subsample=0.8,subsample_freq=1,colsample_bytree=0.8,n_jobs=4,random_state=7,verbose=-1).fit(F[sub],Y[sub,0])
        a=float(np.abs(m1.predict(F[va])-yv).mean()); b=float(np.abs(m2.predict(F[va])-yv).mean())
        print("   %5d      %8.4f   %8.4f   (%+.4f / %+.4f vs champ)  [%.0fs]" % (nn,a,b,a-base,b-base,time.time()-t0), flush=True)
    # in-sample reference (capacity): train on everything incl. valid
    m=CatBoostRegressor(loss_function="MAE",iterations=800,learning_rate=0.05,depth=6,l2_leaf_reg=3.0,verbose=0,
        thread_count=4,random_seed=7,allow_writing_files=False).fit(F,Y[:,0])
    print("   IN-SAMPLE (train incl. valid, N=2754): MAE %.4f  <- capacity floor, not comparable" % float(np.abs(m.predict(F[va])-yv).mean()), flush=True)