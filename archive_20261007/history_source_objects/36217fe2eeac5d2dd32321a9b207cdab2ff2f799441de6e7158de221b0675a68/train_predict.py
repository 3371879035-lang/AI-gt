import os,warnings,zipfile,hashlib,json
warnings.filterwarnings('ignore')
os.environ.setdefault('OMP_NUM_THREADS','4');os.environ.setdefault('OPENBLAS_NUM_THREADS','4');os.environ.setdefault('MKL_NUM_THREADS','4')
import numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler,SplineTransformer
from sklearn.linear_model import Ridge
from catboost import CatBoostRegressor

TCOLS=['total_press_diff','furnace_throat_temp','hot_air_temp','coal_rate','all_quality','air_press_ratio','spout_no']
SEEDS=[42,137,271]

def build(train_samples,train_features,test_samples,test_features,v3_result,output_csv):
    D=train_samples.merge(train_features,on='sample_id',validate='one_to_one')
    T=test_samples.merge(test_features,on='sample_id',validate='one_to_one')
    X=D[TCOLS].to_numpy(float); Xt=T[TCOLS].to_numpy(float); y=np.log(D.tap_time_len.to_numpy(float))
    q=.02
    lo=np.quantile(X,q,axis=0); hi=np.quantile(X,1-q,axis=0)
    Xm=np.clip(X,lo,hi); Xtm=np.clip(Xt,lo,hi)

    st=SplineTransformer(n_knots=5,degree=3,include_bias=False)
    A=st.fit_transform(Xm); V=st.transform(Xtm)
    sc=StandardScaler(); A=sc.fit_transform(A); V=sc.transform(V)
    base=Ridge(alpha=1.0).fit(A,y)
    bt=base.predict(A); bv=base.predict(V)

    ia,ib=TCOLS.index('coal_rate'),TCOLS.index('all_quality')
    sp=SplineTransformer(n_knots=6,degree=3,include_bias=False,knots='quantile')
    P=sp.fit_transform(Xm[:,[ia,ib]]); Q=sp.transform(Xtm[:,[ia,ib]])
    p=P.shape[1]//2
    U,W=P[:,:p],P[:,p:]; R,S=Q[:,:p],Q[:,p:]
    TT=(U[:,:,None]*W[:,None,:]).reshape(len(P),-1)
    TV=(R[:,:,None]*S[:,None,:]).reshape(len(Q),-1)
    sc2=StandardScaler(); TT=sc2.fit_transform(TT); TV=sc2.transform(TV)
    pair=Ridge(alpha=100).fit(TT,y-bt)
    mt=bt+pair.predict(TT); mv=bv+pair.predict(TV)

    direct=[]; residual=[]
    for seed in SEEDS:
        c=CatBoostRegressor(depth=4,iterations=1100,learning_rate=.035,l2_leaf_reg=6,loss_function='RMSE',verbose=False,allow_writing_files=False,thread_count=4,random_seed=seed)
        c.fit(X,y); direct.append(np.exp(c.predict(Xt)))
        r=CatBoostRegressor(depth=2,iterations=1800,learning_rate=.025,l2_leaf_reg=20,loss_function='RMSE',verbose=False,allow_writing_files=False,thread_count=4,random_seed=seed)
        r.fit(X,y-mt); residual.append(np.exp(mv+r.predict(Xt)))

    time=.70*np.mean(residual,axis=0)+.30*np.mean(direct,axis=0)
    assert v3_result.sample_id.astype(str).tolist()==test_samples.sample_id.astype(str).tolist()
    out=pd.DataFrame({'sample_id':test_samples.sample_id.astype(str),
                      'pred_tap_iron':v3_result.pred_tap_iron.to_numpy(float),
                      'pred_tap_time_len':time})
    out.to_csv(output_csv,index=False,float_format='%.10f')
    return out
