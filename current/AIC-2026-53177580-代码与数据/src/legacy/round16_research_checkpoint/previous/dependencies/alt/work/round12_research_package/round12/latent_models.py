"""New latent-coordinate residual hypotheses. Every transform is fit on X_train."""
import numpy as np
from scipy.special import ndtr,ndtri,expit
from sklearn.preprocessing import QuantileTransformer,StandardScaler,PolynomialFeatures
from sklearn.decomposition import PCA,FactorAnalysis,FastICA
from sklearn.mixture import GaussianMixture
from sklearn.linear_model import Ridge,Lasso,ARDRegression,LogisticRegression
from sklearn.ensemble import HistGradientBoostingRegressor,HistGradientBoostingClassifier

class LatentResidual:
 def __init__(self,coordinate='copula',dim=8,basis='poly2',alpha=100.,method='ridge',physics=False):
  self.coordinate=coordinate;self.dim=dim;self.basis=basis;self.alpha=alpha;self.method=method;self.physics=physics
 def raw(self,X):
  a=X.drop(columns=['total_press_diff']).to_numpy().copy()
  if self.physics:
   a=np.c_[a,X.upper_press_diff/X.total_press_diff,X.hot_air_press/X.cold_air_press,X.oxygen/X.air_volume,X.coal_rate/X.air_volume,X.coke_rate/X.fuel_rate,X.consumption*X.all_quality,X.furnace_throat_temp-X.furnace_top_temp_avg,X.air_volume/X.air_speed]
  return a
 def transform(self,X,fit=False):
  a=self.raw(X)
  if fit:self.scaler=StandardScaler().fit(a)
  z=self.scaler.transform(a)
  if self.coordinate!='raw':
   if fit:self.quantile=QuantileTransformer(n_quantiles=min(len(a),300),output_distribution='normal',subsample=None,random_state=42).fit(a)
   z=np.clip(self.quantile.transform(a),-3,3)
  if self.coordinate in ['ica','ica_deflation','pca','factor','mixture']:
   if fit:
    if self.coordinate=='pca':self.reducer=PCA(n_components=self.dim,whiten=True).fit(z)
    elif self.coordinate in ['ica','ica_deflation']:self.reducer=FastICA(n_components=self.dim,algorithm='deflation' if self.coordinate=='ica_deflation' else 'parallel',whiten='unit-variance',random_state=617,max_iter=500,tol=.005).fit(z)
    elif self.coordinate=='factor':self.reducer=FactorAnalysis(n_components=self.dim,random_state=617).fit(z)
    else:self.reducer=GaussianMixture(n_components=self.dim,covariance_type='tied',reg_covar=.1,random_state=617,n_init=2).fit(z)
   if self.coordinate=='mixture':
    r=self.reducer.predict_proba(z);z=np.concatenate([z,r,(r[:,:,None]*z[:,None,:]).reshape(len(z),-1)],axis=1)
   elif self.coordinate=='factor':
    h=self.reducer.transform(z);e=z-(h@self.reducer.components_+self.reducer.mean_);z=np.c_[h,e]
   else:z=self.reducer.transform(z)
  if self.basis=='poly2':
   if fit:self.poly=PolynomialFeatures(2,include_bias=False).fit(z)
   z=self.poly.transform(z)
  elif self.basis=='poly3':
   if fit:self.poly=PolynomialFeatures(3,include_bias=False).fit(z)
   z=self.poly.transform(z)
  elif self.basis=='saturate':
   w=np.tanh(z);z=np.c_[z,w,w*w,w**3,np.sin(z),np.cos(z)]
  elif self.basis=='interact':
   w=np.tanh(z)
   if fit:self.poly=PolynomialFeatures(3,interaction_only=True,include_bias=False).fit(w)
   z=self.poly.transform(w)
  if fit:self.out_scaler=StandardScaler().fit(z)
  return self.out_scaler.transform(z)
 def fit(self,X,y,p):
  z=self.transform(X,True);r=np.log(y)-np.log(p);r[:,0]-=.38*r[:,1]
  self.sigma=r.std(0);self.models=[]
  for j in range(2):
   if self.method=='ridge':m=Ridge(alpha=self.alpha).fit(z,r[:,j])
   elif self.method=='lasso':m=Lasso(alpha=self.alpha,max_iter=3000,tol=1e-5).fit(z,r[:,j])
   elif self.method=='ard':m=ARDRegression(max_iter=150,threshold_lambda=self.alpha).fit(z,r[:,j])
   elif self.method=='sign':m=LogisticRegression(C=1/self.alpha,max_iter=150).fit(z,r[:,j]>0)
   elif self.method=='tree':m=HistGradientBoostingRegressor(max_iter=120,max_leaf_nodes=7,max_depth=3,l2_regularization=self.alpha,learning_rate=.03,loss='absolute_error',random_state=617,min_samples_leaf=70).fit(z,r[:,j])
   elif self.method=='sign_tree':m=HistGradientBoostingClassifier(max_iter=120,max_leaf_nodes=7,max_depth=3,l2_regularization=self.alpha,learning_rate=.03,random_state=617,min_samples_leaf=70).fit(z,r[:,j]>0)
   self.models.append(m)
  return self
 def predict(self,X):
  z=self.transform(X);rs=[]
  for j,m in enumerate(self.models):
   if self.method in ['sign','sign_tree']:r=ndtri(np.clip(m.predict_proba(z)[:,1],.05,.95))*self.sigma[j]
   else:r=m.predict(z)
   rs.append(r)
  r=np.column_stack(rs);r[:,0]+=.38*r[:,1]
  return r
