"""Sparse smooth-residual correction; every transform is fitted on training rows."""
import numpy as np
from sklearn.preprocessing import StandardScaler,PolynomialFeatures,SplineTransformer
from sklearn.linear_model import Lasso

TRIPLE_FEATURES=['spout_no','air_volume','oxygen','hot_air_temp','coal_rate','upper_press_diff','lower_press_diff','air_press_ratio','furnace_throat_temp','pig','all_quality','consumption','fuel_rate']
SPLINE_FEATURES=['spout_no','air_volume','cold_air_press','hot_air_press','oxygen','hot_air_temp','coal_rate','humidity','gas_rate','furnace_top_press','upper_press_diff','lower_press_diff','air_press_ratio','furnace_top_temp_avg','air_speed','furnace_throat_temp','pig','all_quality','consumption','fuel_rate','coke_rate']
class ResidualBasis:
 def __init__(self,kind='triple'):self.kind=kind
 def fit(self,X):
  if self.kind=='triple':
   self.scaler_=StandardScaler().fit(X[TRIPLE_FEATURES]);self.poly_=PolynomialFeatures(3,include_bias=False).fit(np.zeros((1,len(TRIPLE_FEATURES))))
  elif self.kind=='spout':self.spline_=SplineTransformer(n_knots=5,degree=3,knots='quantile',include_bias=False).fit(X[SPLINE_FEATURES])
  else:raise ValueError(self.kind)
  self.output_scaler_=StandardScaler().fit(self.raw(X));return self
 def raw(self,X):
  if self.kind=='triple':return self.poly_.transform(self.scaler_.transform(X[TRIPLE_FEATURES]))
  sp=(X.spout_no.values==2).astype(float)[:,None]
  return np.column_stack([sp,self.spline_.transform(X[SPLINE_FEATURES])*sp])
 def transform(self,X):return self.output_scaler_.transform(self.raw(X))
class SparseCorrection:
 def __init__(self,alpha=.0015,kinds=('triple','spout')):self.alpha=alpha;self.kinds=kinds
 def fit(self,X,y,prediction):
  r=np.log(np.asarray(y)/np.asarray(prediction));self.basis_=[];self.regressors_=[]
  aa=self.alpha if hasattr(self.alpha,'__len__') else [self.alpha]*2
  for j,kind in enumerate(self.kinds):
   if kind is None:self.basis_.append(None);self.regressors_.append(None);continue
   b=ResidualBasis(kind).fit(X);l=Lasso(alpha=aa[j],max_iter=5000,tol=1e-5).fit(b.transform(X),r[:,j]);self.basis_.append(b);self.regressors_.append(l)
  return self
 def predict_log(self,X):
  return np.column_stack([np.zeros(len(X)) if b is None else l.predict(b.transform(X)) for b,l in zip(self.basis_,self.regressors_)])
 def predict(self,X,base_prediction):return np.asarray(base_prediction)*np.exp(self.predict_log(X))
class CorrectedRegressor:
 def __init__(self,base,alpha=.0015,kinds=('triple','spout')):self.base=base;self.alpha=alpha;self.kinds=kinds
 def fit(self,X,y):
  self.base.fit(X,y);self.correction_=SparseCorrection(self.alpha,self.kinds).fit(X,y,self.base.predict(X));return self
 def predict(self,X):return self.correction_.predict(X,self.base.predict(X))
