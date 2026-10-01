"""Restricted physical-label adaptation after honest learned-energy transfer.

Readout scope preserves the complete learned compatibility/encoder/decoder
function and updates only the initial candidate readout. Target-head scope
also adjusts compatibility locations while preserving encoders and curvature.
No deployed checkpoints or query targets enter training.
"""
import importlib.util
from pathlib import Path
import numpy as np
import torch

spec=importlib.util.spec_from_file_location('_frozen_reliable',Path(__file__).with_name('reliable_energy.py'))
reliable=importlib.util.module_from_spec(spec);spec.loader.exec_module(reliable)


class FrozenPhysicalCoding(reliable.ReliableEnergyCoding):
    def __init__(self,config,names,seed):
        if config.get('physical_parameter_scope') not in ('readout','target_heads'):
            raise ValueError('An explicit restricted physical scope is required')
        super().__init__(config,names,seed)

    def transform_manifest(self):
        manifest=super().transform_manifest()
        manifest.update(model_class='FrozenPhysicalCoding',
            physical_parameter_scope=self.config['physical_parameter_scope'],
            frozen_parameter_boundary='All unselected parameters remain bit-identical during physical adaptation',
            frozen_scope_is_not_pretrained_external_weights=True)
        return manifest

    @classmethod
    def load(cls,path):
        saved=torch.load(path,map_location='cpu',weights_only=True);manifest=saved['manifest']
        if manifest.get('model_class')!='FrozenPhysicalCoding':raise ValueError('Wrong model class')
        obj=cls(manifest['config'],manifest['names'],manifest['seed'])
        for key in ('feature_mean','feature_scale','target_location','target_scale','train_mean_y','log_lower','log_upper'):
            setattr(obj,key,np.asarray(manifest[key],float))
        obj.phase_settings=manifest.get('phase_settings',{})
        obj.network=reliable.ReliableEnergyNetwork(obj.config,len(obj.feature_mean))
        obj.network.load_state_dict(saved['network']);obj.network.eval()
        return obj


def fit_predict(config,x,y,parent,qx,qparent,names,seed,selection_y=None,selected_settings=None,callback=lambda:None):
    if selected_settings is not None:
        if 'physical_parameter_scope' not in selected_settings:
            raise ValueError('Refit must freeze the physical parameter scope explicitly')
        if selected_settings.get('learn_reliability',bool(config.get('learn_reliability',True))) != bool(config.get('learn_reliability',True)):
            raise ValueError('Frozen reliability setting mismatch')
    result=reliable.teacher.fit_predict(config,x,y,parent,qx,qparent,names,seed,
        selection_y=selection_y,selected_settings=selected_settings,callback=callback,
        model_class=FrozenPhysicalCoding)
    result['selected_settings']['learn_reliability']=bool(config.get('learn_reliability',True))
    result['model'].phase_settings=result['selected_settings']
    return result
