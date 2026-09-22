from __future__ import annotations
import argparse, os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, SplineTransformer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge
from catboost import CatBoostRegressor

os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
os.environ.setdefault('MKL_NUM_THREADS','4')
SEEDS=[42,137,271]
IRON_FEATURES=['air_volume','oxygen','pig','total_press_diff','consumption','fuel_rate','furnace_throat_temp','hot_air_temp','all_quality','lower_press_diff','coal_rate','air_press_ratio']
TIME_FEATURES=['total_press_diff','furnace_throat_temp','hot_air_temp','coal_rate','all_quality','air_press_ratio','spout_no']

def family(train,test,y,cols):
    X=train[cols].to_numpy(float); Xt=test[cols].to_numpy(float); yy=np.log(y)
    main=make_pipeline(StandardScaler(),SplineTransformer(n_knots=5,degree=3,include_bias=False),Ridge(alpha=1.0))
    main.fit(X,yy); btr=main.predict(X); bte=main.predict(Xt)
    direct=np.zeros(len(test)); residual=np.zeros(len(test))
    for seed in SEEDS:
        c=CatBoostRegressor(depth=4,iterations=1100,learning_rate=.035,l2_leaf_reg=6,loss_function='RMSE',verbose=False,allow_writing_files=False,thread_count=4,random_seed=seed)
        c.fit(X,yy); direct += np.exp(c.predict(Xt))/len(SEEDS)
        r=CatBoostRegressor(depth=3,iterations=1400,learning_rate=.03,l2_leaf_reg=12,loss_function='RMSE',verbose=False,allow_writing_files=False,thread_count=4,random_seed=seed)
        r.fit(X,yy-btr); residual += np.exp(bte+r.predict(Xt))/len(SEEDS)
    return direct,residual

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--data-dir',required=True); ap.add_argument('--v1-result',required=True); ap.add_argument('--output',default='result.csv'); a=ap.parse_args()
    d=a.data_dir
    samples=pd.read_csv(os.path.join(d,'train_samples.csv')); features=pd.read_csv(os.path.join(d,'train_features.csv'))
    ts=pd.read_csv(os.path.join(d,'test_samples.csv')); tf=pd.read_csv(os.path.join(d,'test_features.csv'))
    train=samples.merge(features,on='sample_id',validate='one_to_one'); test=ts.merge(tf,on='sample_id',validate='one_to_one')
    ci,si=family(train,test,train.tap_iron.to_numpy(float),IRON_FEATURES)
    ct,st=family(train,test,train.tap_time_len.to_numpy(float),TIME_FEATURES)
    old=pd.read_csv(a.v1_result); assert old.sample_id.astype(str).tolist()==ts.sample_id.astype(str).tolist()
    iron=.70*(.90*si+.10*ci)+.30*old.pred_tap_iron.to_numpy(float)
    time=.70*st+.30*ct
    out=pd.DataFrame({'sample_id':ts.sample_id.astype(str),'pred_tap_iron':iron,'pred_tap_time_len':time})
    assert len(out)==322 and out.sample_id.is_unique and np.isfinite(out.iloc[:,1:].to_numpy()).all()
    out.to_csv(a.output,index=False,float_format='%.10f')
if __name__=='__main__': main()
