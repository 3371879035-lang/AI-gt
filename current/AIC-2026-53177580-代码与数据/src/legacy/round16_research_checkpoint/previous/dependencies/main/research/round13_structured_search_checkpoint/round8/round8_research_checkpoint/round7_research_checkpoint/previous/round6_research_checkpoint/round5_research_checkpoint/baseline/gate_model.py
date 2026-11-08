import numpy as np
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from round3_model import Round3Regressor, FEATURES
from pure_model import TIME, IRON

class GatedRegressor:
    def __init__(self, alpha=1000., scale=.5, all_features=False):
        self.alpha=alpha;self.scale=scale;self.all_features=all_features

    def fit(self,X,y):
        X=X[FEATURES];y=np.asarray(y)
        self.base_=Round3Regressor().fit(X,y)
        self.columns_=FEATURES if self.all_features else list(dict.fromkeys(['spout_no']+TIME+IRON+['coal_rate','all_quality']))
        self.feature_scaler_=StandardScaler().fit(X[self.columns_])
        z=self.feature_scaler_.transform(X[self.columns_]);z=np.c_[np.ones(len(z)),z,z*z]
        a=np.zeros_like(y);b=np.zeros_like(y)
        for tr,va in KFold(3,shuffle=True,random_state=4177).split(X):
            m=Round3Regressor().fit(X.iloc[tr],y[tr]);a[va]=m.main_.predict(X.iloc[va]);b[va]=m.previous_.predict(X.iloc[va])
        p=.7*a+.3*b;self.scales_=[];self.models_=[]
        for j in range(2):
            design=z*np.log(a[:,j]/b[:,j])[:,None]
            scale=StandardScaler(with_mean=False).fit(design)
            model=Ridge(alpha=self.alpha,fit_intercept=False).fit(scale.transform(design),np.log(y[:,j]/p[:,j]))
            self.scales_.append(scale);self.models_.append(model)
        return self

    def predict(self,X):
        X=X[FEATURES];a=self.base_.main_.predict(X);b=self.base_.previous_.predict(X);p=.7*a+.3*b
        z=self.feature_scaler_.transform(X[self.columns_]);z=np.c_[np.ones(len(z)),z,z*z]
        for j in range(2):
            design=z*np.log(a[:,j]/b[:,j])[:,None]
            p[:,j]*=np.exp(self.scale*self.models_[j].predict(self.scales_[j].transform(design)))
        return p
