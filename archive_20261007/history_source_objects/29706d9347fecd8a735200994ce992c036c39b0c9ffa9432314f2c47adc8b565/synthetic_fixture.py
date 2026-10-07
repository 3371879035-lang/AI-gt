"""Synthetic causal contracts only; never loads competition data or weights."""
from pathlib import Path
import hashlib
import json
import tempfile
import time
import types
import unittest
import numpy as np
import torch
import hidden_innovation_supervision as child

HERE=Path(__file__).resolve().parent
NAMES=['air_volume','cold_air_press','hot_air_press','oxygen','hot_air_temp','coal_rate',
 'humidity','gas_rate','furnace_top_press','upper_press_diff','lower_press_diff','total_press_diff',
 'air_press_ratio','furnace_top_temp_avg','air_speed','furnace_throat_temp','pig','all_quality',
 'consumption','fuel_rate','coke_rate','spout_no']
SOURCE='''import numpy as np
import torch
from torch import nn
def validate_recipe(p):return p
def _model(width,y,cols,p,seed):
    torch.manual_seed(seed)
    class Network(nn.Module):
        def __init__(self):
            super().__init__();self.backbone=nn.Sequential(nn.Linear(width,8),nn.Tanh());self.median_head=nn.Linear(8,1);self.register_buffer('log_center',torch.tensor([4.8]))
        def forward(self,x):return (self.log_center+self.median_head(self.backbone(x))).exp()
    return Network()
'''

def fixture(folder):
    rng=np.random.default_rng(814);x=rng.normal(size=(40,22));x[:,-1]=rng.integers(1,3,len(x))
    query=rng.normal(size=(7,22));query[:,-1]=1
    time_y=125*np.exp(.08*x[:,0]);iron_y=time_y*4.2*np.exp(.1*x[:,1])
    y=np.c_[iron_y,time_y];parent=np.c_[np.full(len(x),530.),np.full(len(x),120.)]
    qp=np.c_[np.full(len(query),530.),np.full(len(query),120.)]
    td=Path(folder);src=td/'fixture_source.py';src.write_text(SOURCE,'utf-8')
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    module=types.ModuleType('_test_fixture');exec(SOURCE,module.__dict__);entries=[]
    for i in range(3):
        recipe=dict(input_features=NAMES[:5],mode='median_mae');net=module._model(5,np.ones((2,2)),[1],recipe,30+i)
        cp=dict(recipe=recipe,cols=[1],seed=30+i,state_dict=net.state_dict(),
                center=x[:,:5].mean(0).tolist(),scale=x[:,:5].std(0).tolist())
        weights=td/('weights'+str(i)+'.pt');torch.save(cp,weights)
        metadata=td/('metadata'+str(i)+'.json')
        metadata.write_text(json.dumps(dict(fit_idx=list(range(len(x))),evaluation_labels_used=False,
            source_sha256=sha(src),weights_sha256=sha(weights))),'utf-8')
        entries.append(dict(member_id=str(i),checkpoint_path=str(weights),checkpoint_sha256=sha(weights),
            metadata_path=str(metadata),metadata_sha256=sha(metadata),source_path=str(src),source_sha256=sha(src),coefficient=1.))
    config={**child.DEFAULTS,'required_expert_count':3,'max_epochs':2,'auxiliary_max_epochs':2,
            'warm_entries':entries,'fit_idx':list(range(len(x))),
            'query_idx':list(range(len(x),len(x)+len(query)))}
    return config,x,y,parent,query,qp


