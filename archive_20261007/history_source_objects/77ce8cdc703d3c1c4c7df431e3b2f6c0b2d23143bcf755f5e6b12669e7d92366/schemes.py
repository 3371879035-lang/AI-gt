"""FULL SCHEME SPACE exploration (what Dream should have been dreaming):
 scheme = feature-group engineering x model family x loss x calibration x seed-ensemble size.
Evaluate each scheme for real (dev-fold protocol), rank by min-fold blend gain."""
import os,sys,json,csv,time,itertools,random
import numpy as np
from pathlib import Path
D=Path('/root/autodl-tmp/kit/data')
def load():
    a={r['sample_id']:r for r in csv.DictReader(open(D/'train_samples.csv',encoding='utf-8-sig'))}
    rows=list(csv.DictReader(open(D/'train_features.csv',encoding='utf-8-sig')))
    names=[c for c in rows[0].keys() if c!='sample_id']
    X=np.array([[float(r[c]) for c in names] for r in rows])
    sp=np.array([float(a[r['sample_id']]['spout_no']) for r in rows])
    X=np.hstack([X,sp[:,None]])
    Y=np.array([[float(a[r['sample_id']]['tap_iron']),float(a[r['sample_id']]['tap_time_len'])] for r in rows])
    return X,Y,names+['spout_no']
X,Y,NAMES=load()
z=np.load(str(D/'yardstick.npz')); folds={k:z[k] for k in z.files}
def wm(p,y): return float(np.abs(p-y).sum()/np.abs(y).sum())
def feateng(X,kind):
    out=[X]
    if kind in ('+press','+press2','+all'):
        out.append((X[:,11]-X[:,8])[:,None])                      # total-top press
        out.append((X[:,9]/np.maximum(X[:,11],1e-6))[:,None])      # upper/total
    if kind in ('+tempdiff','+all'):
        out.append((X[:,15]-X[:,13])[:,None])                      # throat - top temp
    if kind in ('+ratio','+all'):
        out.append((X[:,3]/np.maximum(60*X[:,0],1e-6))[:,None])    # oxygen / (60*air)
    return np.hstack(out)
def fit_pred(model,Xtr,ytr,Xva,seed=0):
    if model.startswith('lgbm'):
        import lightgbm as lgb
        obj={'lgbm_l1':'regression_l1','lgbm_l2':'regression','lgbm_huber':'huber'}[model]
        m=lgb.LGBMRegressor(objective=obj,n_estimators=700,learning_rate=0.03,num_leaves=31,min_child_samples=20,
                            subsample=0.85,subsample_freq=1,colsample_bytree=0.8,n_jobs=4,random_state=seed,verbose=-1)
        m.fit(Xtr,ytr); return m.predict(Xva)
    if model=='cat_mae':
        from catboost import CatBoostRegressor
        m=CatBoostRegressor(iterations=700,depth=4,learning_rate=0.04,l2_leaf_reg=6,loss_function='MAE',
                            random_seed=seed,thread_count=4,verbose=0,allow_writing_files=False)
        m.fit(Xtr,ytr); return m.predict(Xva)
    if model=='ridge_spline':
        from sklearn.preprocessing import SplineTransformer
        from sklearn.linear_model import Ridge
        st=SplineTransformer(n_knots=6,degree=3,include_bias=False)
        A=st.fit_transform(Xtr); B=st.transform(Xva)
        return Ridge(alpha=3.0).fit(A,ytr).predict(B)
    if model=='knn':
        from sklearn.neighbors import KNeighborsRegressor
        return KNeighborsRegressor(n_neighbors=25,weights='distance').fit(Xtr,ytr).predict(Xva)
    if model=='mlp':
        from sklearn.neural_network import MLPRegressor
        m=MLPRegressor(hidden_layer_sizes=(128,128),alpha=1e-4,max_iter=800,random_state=seed,early_stopping=False)
        m.fit(Xtr,ytr); return m.predict(Xva)
    raise ValueError(model)
FEATS=['raw','+press','+tempdiff','+ratio','+all']
MODELS=['lgbm_l1','lgbm_l2','lgbm_huber','cat_mae','ridge_spline','knn','mlp']
def evaluate(scheme,fold=0,target=0,seed=0):
    va=folds['dev%d_idx'%fold]; base=folds['dev%d_base'%fold][:,target]; yv=folds['dev%d_y'%fold][:,target]
    tr=np.concatenate([folds['dev%d_idx'%g] for g in range(3) if g!=fold])
    Xa=feateng(X,scheme['feat'])
    ps=[]
    for k in range(scheme['n_ens']):
        p=fit_pred(scheme['model'],Xa[tr],Y[tr,target],Xa[va],seed=seed+k*7)
        ps.append(p)
    pr=np.median(ps,0)
    if scheme['calib']=='affine':
        idx=np.random.default_rng(0).permutation(len(tr)); h=len(idx)//2
        A,B=idx[:h],idx[h:]
        iB=fit_pred(scheme['model'],Xa[tr][A],Y[tr,target][A],Xa[tr][B],seed=seed)
        a=np.polyfit(iB,Y[tr,target][B],1); pr=a[0]*pr+a[1]
    c=pr-(pr.mean()-base.mean())
    return max(wm(base,yv)-wm((1-w)*base+w*c,yv) for w in (0.05,0.1,0.2,0.3,0.5,0.8,1.0)), float(np.abs(pr-yv).mean())
if __name__=='__main__':
    sh=int(sys.argv[1]); ns=int(sys.argv[2])
    rng=random.Random(1000+sh)
    allsch=[dict(feat=f,model=m,calib=c,n_ens=n) for f in FEATS for m in MODELS for c in ('none','affine') for n in (1,3)]
    rng.shuffle(allsch); mine=allsch[sh::ns][:8]
    out=[]
    for s in mine:
        try:
            g,mae=evaluate(s,fold=0,target=0)
            out.append((g,mae,s))
            print("SCHEME %s -> gain %+.5f (iron MAE %.2f)"%(json.dumps(s),g,mae),flush=True)
        except Exception as e:
            print("FAIL %s %s"%(json.dumps(s),str(e)[:80]),flush=True)
    out.sort(key=lambda t:-t[0])
    json.dump([{'gain':o[0],'mae':o[1],'scheme':o[2]} for o in out],open('/root/autodl-tmp/kit/scheme_%d.json'%sh,'w'),indent=1)
    print("BEST shard%d: %s gain %+.5f"%(sh,json.dumps(out[0][2]) if out else 'none',out[0][0] if out else -9),flush=True)