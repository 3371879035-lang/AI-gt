import numpy as np, pandas as pd
from catboost import CatBoostRegressor

IC=['air_volume','oxygen','pig','total_press_diff','consumption','fuel_rate','furnace_throat_temp','hot_air_temp','all_quality','lower_press_diff','coal_rate','air_press_ratio']
TC=['total_press_diff','furnace_throat_temp','hot_air_temp','coal_rate','all_quality','air_press_ratio','spout_no']
UC=list(dict.fromkeys(IC+TC))
SEEDS=[42,137,271]
PD=dict(depth=4,iterations=1100,learning_rate=.035,l2_leaf_reg=6,loss_function='RMSE')

def build(train_samples,train_features,test_samples,test_features,v3_result):
    D=train_samples.merge(train_features,on='sample_id',validate='one_to_one')
    T=test_samples.merge(test_features,on='sample_id',validate='one_to_one')
    assert v3_result.sample_id.astype(str).tolist()==test_samples.sample_id.astype(str).tolist()
    X=D[UC].to_numpy(float); Xt=T[UC].to_numpy(float)
    yi=D.tap_iron.to_numpy(float); yt=D.tap_time_len.to_numpy(float)
    c=.35
    z=np.log(yi)-c*np.log(yt)
    pz=np.zeros(len(T))
    for sd in SEEDS:
        m=CatBoostRegressor(verbose=False,allow_writing_files=False,thread_count=4,random_seed=sd,**PD)
        m.fit(X,z)
        pz+=m.predict(Xt)/len(SEEDS)
    latent=np.exp(pz+c*np.log(v3_result.pred_tap_time_len.to_numpy(float)))
    iron=.75*v3_result.pred_tap_iron.to_numpy(float)+.25*latent
    return pd.DataFrame({'sample_id':test_samples.sample_id.astype(str),
                         'pred_tap_iron':iron,
                         'pred_tap_time_len':v3_result.pred_tap_time_len.to_numpy(float)})
