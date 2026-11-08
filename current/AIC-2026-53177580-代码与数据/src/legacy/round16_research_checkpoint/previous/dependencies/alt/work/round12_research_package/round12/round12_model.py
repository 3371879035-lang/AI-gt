"""Frozen research candidate; no platform score is known for this version."""
from common12 import *
from latent_models import LatentResidual
from generative_model import GenerativeShape
from pair_model import PairGeometry
import warnings

class Round12Regressor:
 def __init__(self,config=None):
  self.config=json.loads((ROOT/'frozen_config.json').read_text()) if config is None else config
 def fit(self,X,y):
  X=X[FEATURES];y=np.asarray(y,float)
  with warnings.catch_warnings(record=True) as caught:
   warnings.simplefilter('always')
   self.base=Round9Regressor().fit(X,y);p=self.base.predict(X)
   self.latent=LatentResidual(coordinate=self.config.get('latent_coordinate','ica'),dim=12,basis='poly2',alpha=1000,method='sign',physics=True).fit(X,y,p)
   self.gen=GenerativeShape(target='time',center='trim',center_strength=10,scale_strength=3,share='lattice').fit(X,y)
   self.pair=PairGeometry(mode='radial',alpha=1).fit(X,y,p)
  self.fit_warnings=[{'category':type(w.message).__name__,'message':str(w.message)} for w in caught]
  return self
 def predict(self,X):
  X=X[FEATURES];p=self.base.predict(X)
  ld=self.latent.predict(X);d=self.gen.predict(X)-self.base.reference('time').predict(X);gd=np.c_[.38*d,d];pd=self.pair.predict(X)
  a,b,c=self.config['steps'];return p*np.exp(a*ld+b*gd+c*pd)
