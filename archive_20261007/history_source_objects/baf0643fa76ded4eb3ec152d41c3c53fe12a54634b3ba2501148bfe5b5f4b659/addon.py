"""A bounded development-informed extension. No confirmation-score adaptation."""
import numpy as np
from catboost import CatBoostRegressor
from sklearn.preprocessing import SplineTransformer,StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge
from models import Model,CONFIG
EXTRA={
 'spline_res3':('raw','residual',dict(depth=3,iterations=1400,learning_rate=.03,l2_leaf_reg=12,loss_function='RMSE')),
 'spline_res4':('raw','residual',dict(depth=4,iterations=1100,learning_rate=.035,l2_leaf_reg=12,loss_function='RMSE')),
 'spline_res_physics':('physics','residual',dict(depth=3,iterations=1400,learning_rate=.03,l2_leaf_reg=12,loss_function='RMSE')),
 'spline_res_log':('raw','residuallog',dict(depth=3,iterations=1400,learning_rate=.03,l2_leaf_reg=12,loss_function='RMSE')),
 'cat4_long':('raw','cat',dict(depth=4,iterations=2600,learning_rate=.025,l2_leaf_reg=10,loss_function='RMSE')),
 'cat4_log_physics':('physics','catlog',dict(depth=4,iterations=1100,learning_rate=.035,l2_leaf_reg=6,loss_function='RMSE')),
 'cat4_log_structure':('structure','catlog',dict(depth=4,iterations=1100,learning_rate=.035,l2_leaf_reg=6,loss_function='RMSE')),
 'cat4_log_mae':('raw','catlog',dict(depth=4,iterations=1500,learning_rate=.035,l2_leaf_reg=6,loss_function='MAE')),
}
CONFIG.update(EXTRA)
class AddModel(Model):
 def fit(self,x,y,views,prepared=None):
    view,fam,par=CONFIG[self.key]
    if not fam.startswith('residual'):return super().fit(x,y,views,prepared)
    self.view=view;self.family=fam;self.config=par.copy();self.n_train_=len(y)
    a=prepared[view] if prepared is not None else views.get(x,view)
    raw=prepared['raw'] if prepared is not None else views.get(x,'raw')
    yy=np.log(y) if fam=='residuallog' else np.asarray(y)
    self.c=yy.mean(0);self.s=np.maximum(yy.std(0),1e-8);yy=(yy-self.c)/self.s
    self.base=make_pipeline(SplineTransformer(n_knots=5,degree=3,include_bias=False,knots='quantile',extrapolation='linear'),StandardScaler(),Ridge(alpha=3.)).fit(raw,yy)
    residual=yy-self.base.predict(raw)
    p=par.copy();p.update(random_seed=self.seed,thread_count=1,verbose=False,allow_writing_files=False)
    if self.small:p['iterations']=5
    self.m=[CatBoostRegressor(**p).fit(a,residual[:,j]) for j in range(2)]
    return self
 def predict(self,x,views,prepared=None):
    if not self.family.startswith('residual'):return super().predict(x,views,prepared)
    a=prepared[self.view] if prepared is not None else views.get(x,self.view)
    raw=prepared['raw'] if prepared is not None else views.get(x,'raw')
    z=self.base.predict(raw)+np.column_stack([v.predict(a) for v in self.m])
    p=z*self.s+self.c
    if self.family=='residuallog':p=np.exp(p)
    return np.maximum(p,0.)

def dependencies(names):
 from models import DERIVED
 s=set(names)
 for k in list(s):
    if k in DERIVED:s.update(DERIVED[k]);s.remove(k)
 return sorted(s)
