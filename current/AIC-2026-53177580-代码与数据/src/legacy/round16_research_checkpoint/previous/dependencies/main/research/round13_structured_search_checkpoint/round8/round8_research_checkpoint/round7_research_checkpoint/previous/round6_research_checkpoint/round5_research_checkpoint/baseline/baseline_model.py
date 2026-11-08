"""Smooth regressors fit only from passed training rows; no identifiers used."""
import numpy as np
from sklearn.base import BaseEstimator,RegressorMixin,TransformerMixin
from sklearn.preprocessing import StandardScaler,SplineTransformer,QuantileTransformer
from sklearn.linear_model import Ridge

FEATURES=['spout_no','air_volume','cold_air_press','hot_air_press','oxygen','hot_air_temp','coal_rate','humidity','gas_rate','furnace_top_press','upper_press_diff','lower_press_diff','total_press_diff','air_press_ratio','furnace_top_temp_avg','air_speed','furnace_throat_temp','pig','all_quality','consumption','fuel_rate','coke_rate']

def matrix(X):
    return X[FEATURES].to_numpy() if hasattr(X,'columns') else np.asarray(X)

class FocusedSmoothFeatures(TransformerMixin,BaseEstimator):
    def __init__(self,raw_knots=8,quantile_knots=0,pair_kind='rankpoly',pair_degree=3,pair_knots=5,knots='uniform',main_features=None):
        self.raw_knots=raw_knots; self.quantile_knots=quantile_knots; self.pair_kind=pair_kind; self.pair_degree=pair_degree; self.pair_knots=pair_knots; self.knots=knots
        self.main_features=main_features
    def fit(self,X,y=None):
        X=matrix(X)
        self.raw_scaler_=StandardScaler().fit(X)
        self.quantile_=QuantileTransformer(n_quantiles=min(500,len(X)),output_distribution='uniform',random_state=123).fit(X)
        self.main_idx_=[FEATURES.index(c) for c in self.main_features] if self.main_features is not None else list(range(len(FEATURES)))
        self.raw_spline_=SplineTransformer(n_knots=self.raw_knots,degree=3,knots=self.knots,include_bias=False,extrapolation='linear').fit(X[:,self.main_idx_]) if self.raw_knots else None
        Q=self.quantile_.transform(X)*2-1
        self.q_spline_=SplineTransformer(n_knots=self.quantile_knots,degree=3,include_bias=False,extrapolation='linear').fit(Q[:,self.main_idx_]) if self.quantile_knots else None
        self.pair_idx_=[FEATURES.index('coal_rate'),FEATURES.index('all_quality')]
        Z=self._pair_base(X)
        self.pair_splines_=[]
        if 'spline' in self.pair_kind:
            for j in range(2):
                self.pair_splines_.append(SplineTransformer(n_knots=self.pair_knots,degree=3,include_bias=False,extrapolation='linear').fit(Z[:,[j]]))
        self.feature_scaler_=StandardScaler().fit(self._design(X))
        return self
    def _pair_base(self,X):
        if self.pair_kind.startswith('rank'): return self.quantile_.transform(X)[:,self.pair_idx_]*2-1
        z=self.raw_scaler_.transform(X)[:,self.pair_idx_]
        if self.pair_kind.startswith('tanh'): return np.tanh(z)
        return z
    def _design(self,X):
        columns=[X[:,self.main_idx_]]
        if self.raw_spline_ is not None: columns.append(self.raw_spline_.transform(X[:,self.main_idx_]))
        if self.q_spline_ is not None: columns.append(self.q_spline_.transform((self.quantile_.transform(X)*2-1)[:,self.main_idx_]))
        if self.pair_kind != 'none':
            z=self._pair_base(X)
            if 'spline' in self.pair_kind:
                a,b=[s.transform(z[:,[j]]) for j,s in enumerate(self.pair_splines_)]
                pair=(a[:,:,None]*b[:,None,:]).reshape(len(X),-1)
            else:
                a=np.column_stack([z[:,0]**i for i in range(1,self.pair_degree+1)])
                b=np.column_stack([z[:,1]**i for i in range(1,self.pair_degree+1)])
                pair=(a[:,:,None]*b[:,None,:]).reshape(len(X),-1)
            columns.append(pair)
        return np.column_stack(columns)
    def transform(self,X):
        return self.feature_scaler_.transform(self._design(matrix(X)))

class FocusedSmoothRegressor(RegressorMixin,BaseEstimator):
    def __init__(self,raw_knots=8,quantile_knots=0,pair_kind='rankpoly',pair_degree=3,pair_knots=5,knots='uniform',alpha=10,power=0,main_features=None):
        self.raw_knots=raw_knots; self.quantile_knots=quantile_knots; self.pair_kind=pair_kind; self.pair_degree=pair_degree; self.pair_knots=pair_knots; self.knots=knots; self.alpha=alpha; self.power=power
        self.main_features=main_features
    def fit(self,X,y):
        self.design_=FocusedSmoothFeatures(self.raw_knots,self.quantile_knots,self.pair_kind,self.pair_degree,self.pair_knots,self.knots,self.main_features)
        a=self.design_.fit_transform(X)
        yt=np.log(y) if self.power==0 else np.asarray(y)**self.power
        self.model_=Ridge(alpha=self.alpha).fit(a,yt)
        return self
    def predict(self,X):
        z=self.model_.predict(self.design_.transform(X))
        return np.exp(z) if self.power==0 else np.maximum(z,0)**(1/self.power)

class CoupledSmoothRegressor(RegressorMixin,BaseEstimator):
    """Fit time and an iron/time ratio; use predicted time at inference."""
    def __init__(self,iron_config=None,time_config=None,beta=0.4):
        self.iron_config=iron_config;self.time_config=time_config;self.beta=beta
    def fit(self,X,y):
        y=np.asarray(y)
        self.time_model_=FocusedSmoothRegressor(**(self.time_config or {}))
        self.iron_model_=FocusedSmoothRegressor(**(self.iron_config or {}))
        self.time_model_.fit(X,y[:,1])
        self.iron_model_.fit(X,y[:,0]/y[:,1]**self.beta)
        return self
    def predict(self,X):
        time=self.time_model_.predict(X)
        iron=self.iron_model_.predict(X)*time**self.beta
        return np.column_stack([iron,time])

class SmoothEnsembleRegressor(RegressorMixin,BaseEstimator):
    def __init__(self,component_configs):
        self.component_configs=component_configs
    def fit(self,X,y):
        self.models_=[CoupledSmoothRegressor(**config).fit(X,y) for config in self.component_configs]
        return self
    def predict(self,X):
        return np.mean([model.predict(X) for model in self.models_],axis=0)


class SemifinalRegressor(SmoothEnsembleRegressor):
    """The frozen competition model; all hyperparameters are shipped in config.json."""
    def __init__(self):
        import json
        from pathlib import Path
        config=json.loads((Path(__file__).resolve().parent / "config.json").read_text(encoding="utf-8"))
        super().__init__(config["component_configs"])
