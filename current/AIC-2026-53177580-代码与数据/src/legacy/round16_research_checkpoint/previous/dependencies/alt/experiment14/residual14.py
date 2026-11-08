import numpy as np
from sklearn.preprocessing import PolynomialFeatures,StandardScaler,QuantileTransformer
from sklearn.decomposition import PCA,FastICA
from sklearn.linear_model import Ridge,LogisticRegression
from scipy.special import expit

class Residual14:
 def __init__(self,coordinate='activation',degree=2,alpha=1000,signal='sign',weight=0.,features='all',seed=1401,dim=12):
  self.coordinate=coordinate;self.degree=degree;self.alpha=alpha;self.signal=signal;self.weight=weight;self.features=features;self.seed=seed;self.dim=dim
 def raw(self,X):
  a=X[self.cols].to_numpy()
  a=np.column_stack([a,(X.spout_no.to_numpy()==2).astype(float)])
  if self.coordinate=='activation':
   ai=self.im.design(self.im.coords(X),(X.spout_no.to_numpy()==2).astype(float),self.im.p)[0][:,2:]
   at=self.tm.design(self.tm.coords(X),(X.spout_no.to_numpy()==2).astype(float),self.tm.p)[0][:,2:]
   a=np.column_stack([a,ai,at])
  return a
 def basis(self,X,fit=False):
  a=self.raw(X)
  if fit:self.scaler=StandardScaler().fit(a)
  a=self.scaler.transform(a)
  if self.coordinate in ['quantile','rank']:
   if fit:self.qt=QuantileTransformer(n_quantiles=min(200,len(a)),output_distribution='normal' if self.coordinate=='quantile' else 'uniform',random_state=self.seed).fit(a)
   a=self.qt.transform(a)
   if self.coordinate=='rank':a=(a-.5)*3.464
  if self.coordinate in ['pca','ica','icatanh']:
   if fit:
    self.projector=PCA(n_components=min(self.dim,a.shape[1]),whiten=True,svd_solver='full').fit(a) if self.coordinate=='pca' else FastICA(n_components=min(self.dim,a.shape[1]),algorithm='deflation',whiten='unit-variance',random_state=self.seed,max_iter=600,tol=.001).fit(a)
   a=self.projector.transform(a)
  if self.coordinate in ['activation','tanh','icatanh']:a=np.tanh(a)
  if fit:self.poly=PolynomialFeatures(self.degree,include_bias=False).fit(a)
  z=self.poly.transform(a)
  if fit:self.basescale=StandardScaler().fit(z)
  return np.clip(self.basescale.transform(z),-10,10)
 def fit(self,X,y,ptr,tm,im):
  self.cols=[c for c in X.columns if c!='spout_no']
  if self.features=='core':self.cols=list(dict.fromkeys(tm.features+im.features+['coal_rate','all_quality']))
  self.tm,self.im=tm,im;z=self.basis(X,True);r=np.log(y/ptr);r[:,0]-=.38*r[:,1]
  self.models=[];self.scale=[]
  for j in range(2):
   scale=np.std(r[:,j]);w=ptr[:,j]**self.weight;w=w/w.mean()
   if self.signal=='sign':
    t=(r[:,j]>0).astype(int);m=LogisticRegression(C=1/self.alpha,fit_intercept=True,solver='lbfgs',max_iter=500,tol=1e-6).fit(z,t,sample_weight=w);self.scale.append(scale*np.sqrt(np.pi/8))
   else:
    if self.signal=='linear':t=r[:,j]
    elif self.signal=='smooth':t=scale*np.tanh(r[:,j]/scale)
    elif self.signal=='cubic':t=(r[:,j]**3-3*scale**2*r[:,j])/(3*scale**2)
    elif self.signal=='skew':t=(r[:,j]**2-scale**2)/(2*scale)
    m=Ridge(alpha=self.alpha).fit(z,t,sample_weight=w);self.scale.append(1.)
   self.models.append(m)
  return self
 def predict(self,X):
  z=self.basis(X);p=np.column_stack([(m.decision_function(z) if self.signal=='sign' else m.predict(z))*s for m,s in zip(self.models,self.scale)])
  p[:,0]+=.38*p[:,1];return p
