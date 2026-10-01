"""Full-input shared target path and candidate-dependent group reliability.

The shared path can express cross-group information directly. Group heads learn
local deviations around it. Reliability weights are positive, bounded away from
zero and sum to one; their target dependence is differentiated during joint
target/latent inverse updates. They never inspect labels at prediction time.
"""
from pathlib import Path
import importlib.util
import numpy as np
import torch
from torch import nn

spec=importlib.util.spec_from_file_location('_reliable_teacher',Path(__file__).with_name('teacher_energy.py'))
teacher=importlib.util.module_from_spec(spec);spec.loader.exec_module(teacher)


class ReliableEnergyNetwork(teacher.TeacherEnergyNetwork):
    def __init__(self,config,n_features):
        super().__init__(config,n_features)
        self.shared_target=nn.Linear(n_features,2)
        nn.init.zeros_(self.shared_target.weight);nn.init.zeros_(self.shared_target.bias)
        self.learn_reliability=bool(config.get('learn_reliability',True))
        if self.learn_reliability:
            self.reliability=nn.Sequential(nn.Linear(self.dim+2,8),nn.SiLU(),nn.Linear(8,1))
            nn.init.zeros_(self.reliability[-1].weight);nn.init.zeros_(self.reliability[-1].bias)

    def initial_target(self,x,z):
        return super().initial_target(x,z)+self.shared_target(x)

    def target_estimates(self,x,z):
        return self.group_targets(z)+self.shared_target(x)[:,None,:]

    def group_reliability(self,z,target):
        if not self.learn_reliability:return z.new_full(z.shape[:2],1./z.shape[1])
        state=torch.cat([z,target[:,None,:].expand(-1,z.shape[1],-1)],2)
        return .1/z.shape[1]+.9*torch.softmax(self.reliability(state).squeeze(2),1)

    def energy_components(self,x,z,target,anchor):
        terms=super().energy_components(x,z,target,anchor)
        raw=self.precision_head(torch.cat([z.mean(1),target],1))
        a,b=.5+torch.sigmoid(raw[:,0]),.5+torch.sigmoid(raw[:,2])
        c=.25*torch.tanh(raw[:,1])
        residual=target[:,None,:]-self.target_estimates(x,z)
        u=a[:,None]*residual[:,:,0]
        v=c[:,None]*residual[:,:,0]+b[:,None]*residual[:,:,1]
        terms['target_compatibility']=.25*((u.square()+v.square())*self.group_reliability(z,target)).sum(1)
        return terms


class ReliableEnergyCoding(teacher.TeacherEnergyCoding):
    def initialize(self,x,y,parent=None):
        target=super().initialize(x,y,parent)
        # Keep every shared parameter identical to the same-seed teacher
        # network. Only new paths are initialized, without pretrained weights.
        common=self.network.state_dict()
        torch.manual_seed(self.seed+311)
        self.network=ReliableEnergyNetwork(self.config,len(self.feature_mean))
        self.network.load_state_dict(common,strict=False)
        return target

    def transform_manifest(self):
        m=super().transform_manifest()
        m.update(model_class='ReliableEnergyCoding',
            structural_change='Shared full-input target function plus group deviations and positive candidate-dependent energy reliability',
            reliability_lower_bound='.1 / group_count',reliability_reads_query_labels=False,
            uniform_control=not self.network.learn_reliability)
        return m

    @classmethod
    def load(cls,path):
        saved=torch.load(path,map_location='cpu',weights_only=True);m=saved['manifest']
        if m.get('model_class')!='ReliableEnergyCoding':raise ValueError('Wrong learned energy class')
        obj=cls(m['config'],m['names'],m['seed'])
        for key in ('feature_mean','feature_scale','target_location','target_scale','train_mean_y','log_lower','log_upper'):
            setattr(obj,key,np.asarray(m[key],float))
        obj.phase_settings=m.get('phase_settings',{})
        obj.network=ReliableEnergyNetwork(obj.config,len(obj.feature_mean))
        obj.network.load_state_dict(saved['network']);obj.network.eval()
        return obj


def fit_predict(config,x,y,parent,qx,qparent,names,seed,selection_y=None,selected_settings=None,callback=lambda:None):
    if selected_settings is not None and 'learn_reliability' in selected_settings:
        if selected_settings['learn_reliability']!=bool(config.get('learn_reliability',True)):
            raise ValueError('Frozen reliability control mismatch')
    result=teacher.fit_predict(config,x,y,parent,qx,qparent,names,seed,
        selection_y=selection_y,selected_settings=selected_settings,callback=callback,
        model_class=ReliableEnergyCoding)
    result['selected_settings']['learn_reliability']=bool(config.get('learn_reliability',True))
    result['model'].phase_settings=result['selected_settings']
    return result
