"""Learn from actual excluding expert functions, not another raw-field fit.

Each expert contrast is a separate identity-bearing token. Raw numeric fields
are intentionally excluded in this mechanism; nominal spout remains observed.
The physical feedback loop is inherited, while information representation has
changed from raw measurements/scalar origin to learned functional contrasts.
"""
import joblib
import numpy as np
import torch
from unrolled_target_pc import UnrolledTargetPC, TargetNetwork, fit_predict as fit_unrolled


class ExpertTargetPC(UnrolledTargetPC):
    def raw(self,x):
        contrasts=np.asarray(x,float)[:,self.expert_columns]
        if self.spout is None:return contrasts
        nominal=(x[:,self.spout,None]==self.levels[None,:]).astype(float)
        return np.column_stack([contrasts,nominal])

    def initialize(self,x,y,parent):
        self.expert_columns=[i for i,n in enumerate(self.names) if n.startswith('expert_') or n=='actual_baseline_contrast']
        if len(self.expert_columns)!=20:raise ValueError('Twenty audited expert contrasts required')
        super().initialize(x,y,parent)
        self.groups=[[i] for i in range(20)]
        if len(self.location)>20:self.groups.append(list(range(20,len(self.location))))
        torch.manual_seed(self.seed);self.net=TargetNetwork(self.groups,self.config['attention'])
        return self.transform(x)

    def save(self,path):
        state={k:v for k,v in self.__dict__.items() if k!='net'}
        weights={k:v.detach().numpy() for k,v in self.net.state_dict().items()} if hasattr(self,'net') else None
        joblib.dump({'schema':'expert_target_pc_v1','state':state,'weights':weights},path)

    @classmethod
    def load(cls,path):
        data=joblib.load(path)
        if data['schema']!='expert_target_pc_v1':raise ValueError('Wrong expert-function model')
        obj=cls.__new__(cls);obj.__dict__.update(data['state'])
        if data['weights'] is not None:
            obj.net=TargetNetwork(obj.groups,obj.config['attention'])
            obj.net.load_state_dict({k:torch.tensor(v) for k,v in data['weights'].items()})
        return obj


def fit_predict(*args,**kwargs):return fit_unrolled(*args,**kwargs,model_class=ExpertTargetPC)
