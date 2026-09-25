from __future__ import annotations
import numpy as np
from catboost import CatBoostRegressor
from v16_model import IMQJointBasis
from v17_model import fit_bagged,apply_v17

CONFIG={
 'version':'V18D_cat_bag_combo_96.4723','latent_c':0.35,
 'cat_weight':0.10,'cat_iterations':350,'cat_depth':4,'cat_learning_rate':0.035,
 'cat_l2_leaf_reg':10.0,'cat_loss':'MAE','cat_seed':42,
 'n_bags':32,'fraction':0.8,'bootstrap':True,'bag_seed':891,
 'qlo':0.06,'qhi':0.94,'q06_replacement_weight':0.5
}

def engineered(D):
 x=D.drop(columns=['sample_id','tap_iron','tap_time_len'],errors='ignore').copy();eps=1e-6
 x['press_balance']=x['upper_press_diff']-x['lower_press_diff']
 x['lower_press_share']=x['lower_press_diff']/(x['total_press_diff'].abs()+eps)
 x['upper_press_share']=x['upper_press_diff']/(x['total_press_diff'].abs()+eps)
 x['fuel_quality_ratio']=x['fuel_rate']/(x['all_quality'].abs()+eps)
 x['coke_quality_ratio']=x['coke_rate']/(x['all_quality'].abs()+eps)
 x['coal_coke_ratio']=x['coal_rate']/(x['coke_rate'].abs()+eps)
 x['fuel_coke_ratio']=x['fuel_rate']/(x['coke_rate'].abs()+eps)
 x['air_oxy_ratio']=x['air_volume']/(x['oxygen'].abs()+eps)
 x['thermal_gap']=x['hot_air_temp']-x['furnace_throat_temp']
 return x

class Q06BaggedJointIMQ:
 def __init__(self):self.models=[]
 def fit(self,D,y):
  rng=np.random.default_rng(CONFIG['bag_seed']);size=int(round(len(D)*CONFIG['fraction']))
  for _ in range(CONFIG['n_bags']):
   idx=rng.choice(len(D),size=size,replace=True)
   self.models.append(IMQJointBasis(gamma=.5,centers=13,alpha=.3,qlo=.06,qhi=.94).fit(D.iloc[idx],y[idx]))
  return self
 def predict(self,D):return np.stack([m.predict(D) for m in self.models],axis=0).mean(axis=0)

def fit_v18d_extra(D):
 c=CONFIG['latent_c'];y=np.c_[np.log(D.tap_iron.to_numpy(float)),np.log(D.tap_time_len.to_numpy(float))]
 cat_y=np.log(D.tap_iron.to_numpy(float))-c*np.log(D.tap_time_len.to_numpy(float))
 cat=CatBoostRegressor(iterations=350,depth=4,learning_rate=.035,l2_leaf_reg=10,loss_function='MAE',random_seed=42,verbose=False,thread_count=1,allow_writing_files=False).fit(engineered(D),cat_y)
 X=D.drop(columns=['sample_id','tap_iron','tap_time_len'])
 return {'v17_bag':fit_bagged(D),'q06':Q06BaggedJointIMQ().fit(X,y),'cat':cat}

def apply_v18d(v16,D,extra):
 v17=apply_v17(v16,D,extra['v17_bag']);c=CONFIG['latent_c']
 X=D.drop(columns=['sample_id','tap_iron','tap_time_len'],errors='ignore')
 q=extra['q06'].predict(X);new_lat=np.exp(q[:,0]-c*q[:,1]+c*np.log(v17[:,1]))
 old_lat=2*v17[:,0]-v16[:,0]
 bag=v17[:,0]+CONFIG['q06_replacement_weight']*(new_lat-old_lat)
 i_cat=np.exp(np.asarray(extra['cat'].predict(engineered(D)),float)+c*np.log(v17[:,1]))
 out=v17.copy();out[:,0]=bag+CONFIG['cat_weight']*(i_cat-v17[:,0])
 if not np.isfinite(out).all() or (out<=0).any():raise ValueError('invalid V18D')
 return out
