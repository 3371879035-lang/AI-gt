from __future__ import annotations
import argparse, os
import numpy as np
import pandas as pd
from sklearn.preprocessing import SplineTransformer, StandardScaler
from sklearn.linear_model import Ridge
from catboost import CatBoostRegressor
os.environ.setdefault('OMP_NUM_THREADS','4'); os.environ.setdefault('OPENBLAS_NUM_THREADS','4'); os.environ.setdefault('MKL_NUM_THREADS','4')
SEEDS=[42,137,271]
TCOLS=['total_press_diff','furnace_throat_temp','hot_air_temp','coal_rate','all_quality','air_press_ratio','spout_no']

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--data-dir',required=True); ap.add_argument('--v2-result',required=True); ap.add_argument('--output',default='result.csv'); a=ap.parse_args()
    d=a.data_dir
    samples=pd.read_csv(os.path.join(d,'train_samples.csv')); features=pd.read_csv(os.path.join(d,'train_features.csv'))
    ts=pd.read_csv(os.path.join(d,'test_samples.csv')); tf=pd.read_csv(os.path.join(d,'test_features.csv'))
    train=samples.merge(features,on='sample_id',validate='one_to_one'); test=ts.merge(tf,on='sample_id',validate='one_to_one')
    X=train[TCOLS].to_numpy(float); Xt=test[TCOLS].to_numpy(float); yy=np.log(train.tap_time_len.to_numpy(float))
    st=SplineTransformer(n_knots=5,degree=3,include_bias=False); A=st.fit_transform(X); V=st.transform(Xt)
    sc=StandardScaler(); A=sc.fit_transform(A); V=sc.transform(V)
    base=Ridge(alpha=1.0).fit(A,yy); bt=base.predict(A); bv=base.predict(V)
    ia,ib=TCOLS.index('coal_rate'),TCOLS.index('all_quality')
    sp=SplineTransformer(n_knots=6,degree=3,include_bias=False,knots='quantile')
    P=sp.fit_transform(X[:,[ia,ib]]); Q=sp.transform(Xt[:,[ia,ib]])
    p=P.shape[1]//2; U,W=P[:,:p],P[:,p:]; R,S=Q[:,:p],Q[:,p:]
    Z=(U[:,:,None]*W[:,None,:]).reshape(len(P),-1); Zt=(R[:,:,None]*S[:,None,:]).reshape(len(Q),-1)
    sc2=StandardScaler(); Z=sc2.fit_transform(Z); Zt=sc2.transform(Zt)
    pair=Ridge(alpha=100.0).fit(Z,yy-bt); mt=bt+pair.predict(Z); mv=bv+pair.predict(Zt)
    direct=np.zeros(len(test)); residual=np.zeros(len(test))
    for seed in SEEDS:
        c=CatBoostRegressor(depth=4,iterations=1100,learning_rate=.035,l2_leaf_reg=6,loss_function='RMSE',verbose=False,allow_writing_files=False,thread_count=4,random_seed=seed)
        c.fit(X,yy); direct += np.exp(c.predict(Xt))/len(SEEDS)
        r=CatBoostRegressor(depth=2,iterations=1800,learning_rate=.025,l2_leaf_reg=20,loss_function='RMSE',verbose=False,allow_writing_files=False,thread_count=4,random_seed=seed)
        r.fit(X,yy-mt); residual += np.exp(mv+r.predict(Xt))/len(SEEDS)
    time=.70*residual+.30*direct
    v2=pd.read_csv(a.v2_result); assert v2.sample_id.astype(str).tolist()==ts.sample_id.astype(str).tolist()
    out=pd.DataFrame({'sample_id':ts.sample_id.astype(str),'pred_tap_iron':v2.pred_tap_iron.to_numpy(float),'pred_tap_time_len':time})
    assert len(out)==322 and out.sample_id.is_unique and np.isfinite(out.iloc[:,1:].to_numpy()).all()
    out.to_csv(a.output,index=False,float_format='%.10f')
if __name__=='__main__': main()
