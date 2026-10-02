"""Frozen FIT rank maps change soft path geometry, not hard FIT cut cells."""
import numpy as np
from field_model import create as field_create, recommended_configs as field_configs, digest
from soft_model import validate


class RankMap:
    def __init__(self, fit_x):
        x=np.asarray(fit_x,float)
        if x.ndim!=2 or len(x)<2 or not np.isfinite(x).all():raise ValueError('Finite FIT feature matrix')
        self.columns=[]
        for column in x.T:
            knots,counts=np.unique(column,return_counts=True)
            if len(knots)==1:
                coordinates=np.array([.5])
            else:
                ranks=np.cumsum(counts)-counts+(counts+1)/2
                coordinates=(ranks-ranks[0])/(ranks[-1]-ranks[0])
            self.columns.append((knots.copy(),coordinates.copy()))
        self.sha256=digest(self.columns)

    def transform(self, x):
        x=np.asarray(x,float)
        if x.ndim!=2 or x.shape[1]!=len(self.columns) or not np.isfinite(x).all():raise ValueError('Rank query schema')
        out=np.empty_like(x)
        for j,(knots,coordinates) in enumerate(self.columns):
            out[:,j]=np.interp(x[:,j],knots,coordinates,left=coordinates[0],right=coordinates[-1])
        return out


class RankPosteriorTrees:
    def __init__(self,cfg):
        self.cfg=dict(cfg)
        self.inner=field_create(cfg)
        self.residual=self.inner.residual

    def mapped(self,x):
        x=validate(x,self.residual)
        out=x.copy()
        out[:,:22]=self.rank_map.transform(x[:,:22])
        return out

    @property
    def chains(self):return self.inner.chains

    def fit(self,x,y,selection=None,fixed=None,seed=20261002):
        x=validate(x,self.residual)
        self.rank_map=RankMap(x[:,:22])
        # Frozen refits do not even inspect selection. Inner labels remain in
        # the inherited external checkpoint scorer, not the sampler.
        active=None
        if fixed is None and selection is not None:
            sx,sy=selection
            active=(self.mapped(sx),sy)
        history=self.inner.fit(self.mapped(x),y,selection=active,fixed=fixed,seed=seed)
        for row in history['curves']:
            row['FIT_rank_map_sha256']=self.rank_map.sha256
            row['rank_coordinates_FIT_only']=True
            row['query_tails']='clamped_to_FIT_endpoints'
        history['FIT_rank_map_sha256']=self.rank_map.sha256
        return history

    def predict(self,x):return self.inner.predict(self.mapped(x))


def create(cfg):return RankPosteriorTrees(cfg)


def recommended_configs():
    return [dict(c,method='rank_field_posterior',id=c['id'].replace('F_','R_',1),coordinates='FIT_rank') for c in field_configs()]
