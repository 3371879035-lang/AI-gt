import os,json,hashlib,zipfile,warnings
warnings.filterwarnings('ignore')
os.environ.setdefault('OMP_NUM_THREADS','4');os.environ.setdefault('OPENBLAS_NUM_THREADS','4');os.environ.setdefault('MKL_NUM_THREADS','4')
import numpy as np,pandas as pd
from sklearn.preprocessing import SplineTransformer,StandardScaler
from sklearn.linear_model import Ridge
from catboost import CatBoostRegressor

SEEDS=[42,137,271]
ICOLS=['air_volume','oxygen','pig','total_press_diff','consumption','fuel_rate','furnace_throat_temp','hot_air_temp','all_quality','lower_press_diff','coal_rate','air_press_ratio']

def build(train_samples,train_features,test_samples,test_features,v1_result,v3_result,output_csv):
    D=train_samples.merge(train_features,on='sample_id',validate='one_to_one')
    TST=test_samples.merge(test_features,on='sample_id',validate='one_to_one')
    X=D[ICOLS].to_numpy(float);Xt=TST[ICOLS].to_numpy(float);yy=np.log(D.tap_iron.to_numpy(float))
    st=SplineTransformer(n_knots=5,degree=3,include_bias=False)
    A=st.fit_transform(X);V=st.transform(Xt);sc=StandardScaler();A=sc.fit_transform(A);V=sc.transform(V)
    base=Ridge(alpha=1.0).fit(A,yy);bt=base.predict(A);bv=base.predict(V)
    ia,ib=ICOLS.index('all_quality'),ICOLS.index('coal_rate')
    sp=SplineTransformer(n_knots=4,degree=3,include_bias=False,knots='quantile')
    P=sp.fit_transform(X[:,[ia,ib]]);Q=sp.transform(Xt[:,[ia,ib]])
    p=P.shape[1]//2;U,W=P[:,:p],P[:,p:];R,S2=Q[:,:p],Q[:,p:]
    Z=(U[:,:,None]*W[:,None,:]).reshape(len(P),-1);Zt=(R[:,:,None]*S2[:,None,:]).reshape(len(Q),-1)
    sc2=StandardScaler();Z=sc2.fit_transform(Z);Zt=sc2.transform(Zt)
    pair=Ridge(alpha=30.0).fit(Z,yy-bt);mt=bt+pair.predict(Z);mv=bv+pair.predict(Zt)
    pred_direct=np.zeros(len(TST));pred_res=np.zeros(len(TST))
    for seed in SEEDS:
        c=CatBoostRegressor(depth=4,iterations=1100,learning_rate=.035,l2_leaf_reg=6,loss_function='RMSE',verbose=False,allow_writing_files=False,thread_count=4,random_seed=seed)
        c.fit(X,yy);pred_direct += np.exp(c.predict(Xt))/len(SEEDS)
        r=CatBoostRegressor(depth=1,iterations=2400,learning_rate=.02,l2_leaf_reg=30,loss_function='RMSE',verbose=False,allow_writing_files=False,thread_count=4,random_seed=seed)
        r.fit(X,yy-mt);pred_res += np.exp(mv+r.predict(Xt))/len(SEEDS)
    sub_iron=.70*pred_res+.30*pred_direct
    assert v1_result.sample_id.astype(str).tolist()==test_samples.sample_id.astype(str).tolist()==v3_result.sample_id.astype(str).tolist()
    pred_iron=.70*sub_iron+.30*v1_result.pred_tap_iron.to_numpy(float)
    pred_time=v3_result.pred_tap_time_len.to_numpy(float)
    out=pd.DataFrame({'sample_id':test_samples.sample_id.astype(str),'pred_tap_iron':pred_iron,'pred_tap_time_len':pred_time})
    out.to_csv(output_csv,index=False,float_format='%.10f')
    return out
