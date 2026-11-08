"""Train-only nonlinear-geometry residual model for the frozen round-eight branch."""
import numpy as np
from scipy.spatial.distance import cdist
from scipy.linalg import cho_factor,cho_solve
from sklearn.manifold import Isomap
from sklearn.preprocessing import QuantileTransformer,StandardScaler

class GeometryCorrection:
 def __init__(self,mode='gaussian',neighbors=16,dim=8,kernel='matern',length=.7,alpha=10.):
  self.mode=mode;self.neighbors=neighbors;self.dim=dim;self.kernel=kernel;self.length=length;self.alpha=alpha
 def kernel_matrix(self,z,v):
  r=np.sqrt(cdist(z,v,'sqeuclidean')/self.dim)/self.length
  if self.kernel=='rbf':return np.exp(-.5*r*r)
  return (1+np.sqrt(3)*r)*np.exp(-np.sqrt(3)*r)
 def fit(self,X,y,base_prediction):
  self.cols=[c for c in X.columns if c!='spout_no'];self.input_transform=QuantileTransformer(n_quantiles=300,output_distribution='normal',random_state=42)
  z=self.input_transform.fit_transform(X[self.cols]);self.embedding=Isomap(n_neighbors=self.neighbors,n_components=self.dim,n_jobs=1)
  state=np.random.get_state();np.random.seed(42);z=self.embedding.fit_transform(z);np.random.set_state(state)
  self.output_transform=StandardScaler().fit(z);self.z=self.output_transform.transform(z)
  r=np.log(np.asarray(y)/base_prediction);r[:,0]-=.38*r[:,1];self.mean=r.mean(0);r-=self.mean
  k=self.kernel_matrix(self.z,self.z);k.flat[::len(k)+1]+=self.alpha
  self.coefficient=cho_solve(cho_factor(k,lower=True,check_finite=False),r,check_finite=False)
  # For a precomputed kernel, transform only needs the stored row count here.
  # The distance matrix used by Isomap remains intact; discard the redundant Gram copy.
  self.embedding.kernel_pca_.X_fit_=np.zeros((len(self.z),1))
  return self
 def predict(self,X):
  z=self.input_transform.transform(X[self.cols]);z=self.embedding.transform(z);z=self.output_transform.transform(z)
  d=self.kernel_matrix(z,self.z)@self.coefficient+self.mean;d[:,0]+=.38*d[:,1];return d
